// Branched graphs through the Engine's own path (TOFIX140 A2), against
// PyTorch: Data Input -> Split -> two Dense branches -> Concatenate / Add ->
// MSE. The compiler gives every branch its own shape (Split's two outputs
// differ), ModelBuilder sizes each Dense from the pin that feeds it, and the
// GraphExecutableModel's forward pass and per-pin backward match
// fixtures/branch_graph_pytorch.json (generate_branch_graph_fixtures.py).
// A graph with several losses (TOFIX251 251.15): a trunk with a head per
// loss, both predictions from one forward, one backward of the weighted sum.
#include "oracle/training_oracle_test.h"
#include "../src/core/data_parts.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_executable_model.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_exporter.h"
#include "../src/core/model_importer.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/sequence_pool_layers.h"
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/feature_importance.h>
#include <cyxwiz/portable_random.h>
#include "../src/gui/panels/feature_importance_run.h"
#include <random>
#include "route_qualification_test_fixture.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_pass.h"
#include "../src/core/optimizer_step.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/code_export.h"
#include "../src/core/debug_executor.h"
#include "../src/core/smoke_run_executor.h"
#include "../src/core/debug_loss_metric_explainer.h"
#include "../src/core/model_explain.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_recipe.h"
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/losses/regression.h>
#include "../src/gui/node_import_guardrails.h"
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_results_presentation.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <set>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

// Graph-only: no file loaders, so datasets are not read.
namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string&) { return FileCategory::Tabular; }
}  // namespace cyxwiz::loaders

namespace {

using json = nlohmann::json;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

// Pins: inputs id*100+1.., outputs id*100+11..
gui::MLNode Node(int id, gui::NodeType type, const std::string& name, int inputs, int outputs,
                 std::map<std::string, std::string> parameters = {}) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    for (int i = 0; i < inputs; ++i)
        node.inputs.push_back(Pin(id * 100 + 1 + i, gui::PinType::Tensor, "Input " + std::to_string(i + 1), true));
    for (int i = 0; i < outputs; ++i)
        node.outputs.push_back(Pin(id * 100 + 11 + i, gui::PinType::Tensor, "Output " + std::to_string(i + 1), false));
    node.parameters = std::move(parameters);
    return node;
}

gui::NodeLink Link(int from_node, int from_output, int to_node, int to_input) {
    static int next_id = 1;
    gui::NodeLink link;
    link.id = next_id++;
    link.from_node = from_node;
    link.from_pin = from_node * 100 + 11 + from_output;
    link.to_node = to_node;
    link.to_pin = to_node * 100 + 1 + to_input;
    return link;
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

cyxwiz::Tensor ReadTensor(const json& fixture) {
    const auto shape = fixture.at("shape").get<std::vector<size_t>>();
    const auto values = fixture.at("values").get<std::vector<float>>();
    return cyxwiz::Tensor(shape, values.data(), cyxwiz::DataType::Float32);
}

void CheckClose(const cyxwiz::Tensor& actual, const json& expected, const json& tolerance,
                const std::string& what) {
    const auto shape = expected.at("shape").get<std::vector<size_t>>();
    const auto values = expected.at("values").get<std::vector<float>>();
    Check(actual.Shape() == shape, what + ": shape " + ShapeText(actual.Shape()) + " vs PyTorch " + ShapeText(shape));
    const float absolute = tolerance.at("absolute").get<float>();
    const float relative = tolerance.at("relative").get<float>();
    const float* data = actual.ReadData<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        const float diff = std::fabs(data[i] - values[i]);
        Check(diff <= absolute + relative * std::fabs(values[i]),
              what + ": element " + std::to_string(i) + " is " + std::to_string(data[i]) +
                  ", PyTorch " + std::to_string(values[i]));
    }
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

// Data (1) -> Split (2) -> branches -> merge -> [Dense C] -> MSE (9) -> SGD (10).
Graph BuildGraph(const json& c) {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Rows";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    // The sample shape of the case's input (all but the batch axis).
    const auto input_shape = c.at("input").at("shape").get<std::vector<size_t>>();
    std::string sample_shape = "[";
    for (size_t i = 1; i < input_shape.size(); ++i) {
        sample_shape += (i > 1 ? ", " : "") + std::to_string(input_shape[i]);
    }
    data.parameters = {{"dataset_name", "branch_rows"}, {"shape", sample_shape + "]"}};
    gui::MLNode loss = Node(9, gui::NodeType::MSELoss, "MSE", 0, 0);
    loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(911, gui::PinType::Loss, "Loss", false)};
    gui::MLNode sgd = Node(10, gui::NodeType::SGD, "SGD", 0, 0);
    sgd.inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
    // Split comes from the node factory: its pins and defaults are the contract.
    int next_node_id = 2, next_pin_id = 0;
    auto split = gui::CreateGraphNode(gui::NodeType::Split, "Split", next_node_id, next_pin_id);
    Check(split.inputs.size() == 1 && split.outputs.size() == 2 && split.outputs[0].is_required &&
              !split.outputs[1].is_required && split.parameters["dim"] == "1",
          "Split: one input, Output 1 required, Output 2 optional, dim defaults to 1");
    split.id = 2;
    split.inputs[0].id = 201;
    split.outputs[0].id = 211;
    split.outputs[1].id = 212;
    split.parameters["split_size"] = std::to_string(c.at("split_size").get<int>());
    split.parameters["dim"] = std::to_string(c.at("dim").get<int>());
    const auto units = [&](const char* layer) {
        return std::to_string(c.at("layers").at(layer).at("bias").at("shape")[0].get<size_t>());
    };
    const std::string name = c.at("name").get<std::string>();
    g.nodes = {data, split, loss, sgd};
    g.links = {Link(1, 0, 2, 0), Link(9, 0, 10, 0)};
    gui::NodeLink labels;
    labels.id = 900; labels.from_node = 1; labels.from_pin = 112; labels.to_node = 9; labels.to_pin = 902;
    g.links.push_back(labels);
    const auto to_loss = [&](int from) {
        gui::NodeLink l;
        l.id = 901; l.from_node = from; l.from_pin = from * 100 + 11; l.to_node = 9; l.to_pin = 901;
        g.links.push_back(l);
    };
    if (name == "fanout_residual_concat") {
        // No Split: the data pin feeds three branches directly.
        g.nodes = {data, loss, sgd};
        g.links = {Link(9, 0, 10, 0), labels};
        const auto dense = [&](int id, const char* layer) {
            g.nodes.push_back(Node(id, gui::NodeType::Dense, layer, 1, 1, {{"units", units(layer)}}));
        };
        dense(3, "Dense A1");
        g.nodes.push_back(Node(4, gui::NodeType::ReLU, "ReLU A", 1, 1));
        dense(5, "Dense A2");
        dense(6, "Projection");
        g.nodes.push_back(Node(7, gui::NodeType::Add, "Residual Add", 2, 1));
        g.nodes.push_back(Node(8, gui::NodeType::ReLU, "ReLU", 1, 1));
        dense(11, "Wide");
        g.nodes.push_back(Node(12, gui::NodeType::Tanh, "Tanh", 1, 1));
        g.nodes.push_back(Node(13, gui::NodeType::Concatenate, "Concat", 2, 1, {{"dim", "1"}}));
        dense(14, "Dense C");
        for (const auto& [from, out, to, in] : std::vector<std::tuple<int, int, int, int>>{
                 {1, 0, 3, 0}, {3, 0, 4, 0}, {4, 0, 5, 0}, {1, 0, 6, 0}, {5, 0, 7, 0}, {6, 0, 7, 1}, {7, 0, 8, 0},
                 {1, 0, 11, 0}, {11, 0, 12, 0}, {8, 0, 13, 0}, {12, 0, 13, 1}, {13, 0, 14, 0}}) {
            gui::NodeLink link = Link(from, out, to, in);
            if (from == 1) link.from_pin = 111;  // the data node's Data pin
            g.links.push_back(link);
        }
        to_loss(14);
        return g;
    }
    if (name == "split_bmm") {
        // A = Output 1, B = Output 2: Batch MatMul -> Flatten -> Dense C.
        g.nodes.push_back(Node(5, gui::NodeType::TensorBatchMatMul, "Batch MatMul", 2, 1));
        g.nodes.push_back(Node(6, gui::NodeType::Flatten, "Flatten", 1, 1));
        g.nodes.push_back(Node(7, gui::NodeType::Dense, "Dense C", 1, 1, {{"units", units("Dense C")}}));
        g.links.push_back(Link(2, 0, 5, 0));
        g.links.push_back(Link(2, 1, 5, 1));
        g.links.push_back(Link(5, 0, 6, 0));
        g.links.push_back(Link(6, 0, 7, 0));
        to_loss(7);
        return g;
    }
    if (name.rfind("split_broadcast_", 0) == 0) {
        // A size-1 slice merged with the rest, broadcast as torch does: Add
        // and Average take Output 2 first, Multiply the size-1 Output 1 first.
        const bool multiply = name == "split_broadcast_multiply";
        const gui::NodeType type = multiply ? gui::NodeType::Multiply
                                   : name == "split_broadcast_add" ? gui::NodeType::Add
                                                                   : gui::NodeType::Average;
        g.nodes.push_back(Node(5, type, "Merge", 2, 1));
        g.nodes.push_back(Node(6, gui::NodeType::Flatten, "Flatten", 1, 1));
        g.nodes.push_back(Node(7, gui::NodeType::Dense, "Dense C", 1, 1, {{"units", units("Dense C")}}));
        g.links.push_back(Link(2, multiply ? 0 : 1, 5, 0));
        g.links.push_back(Link(2, multiply ? 1 : 0, 5, 1));
        g.links.push_back(Link(5, 0, 6, 0));
        g.links.push_back(Link(6, 0, 7, 0));
        to_loss(7);
        return g;
    }
    g.nodes.push_back(Node(3, gui::NodeType::Dense, "Dense A", 1, 1, {{"units", units("Dense A")}}));
    g.links.push_back(Link(2, 0, 3, 0));
    if (name == "split_one_branch") {
        to_loss(3);
        return g;
    }
    g.nodes.push_back(Node(4, gui::NodeType::Dense, "Dense B", 1, 1, {{"units", units("Dense B")}}));
    g.links.push_back(Link(2, 1, 4, 0));
    if (name == "split_concat") {
        g.nodes.push_back(Node(5, gui::NodeType::Concatenate, "Concat", 2, 1, {{"dim", "1"}}));
        g.nodes.push_back(Node(6, gui::NodeType::Dense, "Dense C", 1, 1, {{"units", units("Dense C")}}));
        g.links.push_back(Link(3, 0, 5, 0));
        g.links.push_back(Link(4, 0, 5, 1));
        g.links.push_back(Link(5, 0, 6, 0));
        to_loss(6);
    } else {
        g.nodes.push_back(Node(5, gui::NodeType::Add, "Add", 2, 1));
        g.links.push_back(Link(3, 0, 5, 0));
        g.links.push_back(Link(4, 0, 5, 1));
        to_loss(5);
    }
    return g;
}

const cyxwiz::CompiledLayer& LayerNamed(const cyxwiz::TrainingConfiguration& config, const std::string& name,
                                        size_t* index = nullptr) {
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (config.layers[i].name == name) {
            if (index) *index = i;
            return config.layers[i];
        }
    }
    Check(false, "compiled layer missing: " + name);
    return config.layers.front();
}

void PrintIssues(const cyxwiz::TrainingConfiguration& config) {
    for (const auto& issue : config.issues) {
        std::cerr << "  issue(" << (issue.level == cyxwiz::IssueLevel::Error ? "error" : "note") << "): "
                  << issue.node_name << ": " << issue.message << "\n";
    }
}

// One batch: the rows a test reads (TOFIX157, Run Test on a graph model).
class OneBatch final : public cyxwiz::IBatcher {
public:
    OneBatch(cyxwiz::Tensor data, cyxwiz::Tensor labels) : data_(std::move(data)), labels_(std::move(labels)) {}
    cyxwiz::Batch GetNextBatch() override {
        cyxwiz::Batch batch;
        if (done_) return batch;
        done_ = true;
        batch.data = data_;
        batch.labels = labels_;
        batch.size = data_.Shape().front();
        return batch;
    }
    void Reset() override { done_ = false; }
    bool IsEpochComplete() const override { return done_; }
    size_t GetNumBatches() const override { return 1; }
    size_t GetNumSamples() const override { return data_.Shape().front(); }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    cyxwiz::Tensor data_, labels_;
    bool done_ = false;
};

// Run Test on the trained graph (TOFIX157): TestExecutor runs the graph model
// it is handed (it ran only a SequentialModel: "No model is active").
void CheckTestRunsGraphModel(const std::string& name, const cyxwiz::TrainingConfiguration& config,
                             std::shared_ptr<cyxwiz::IExecutableModel> model, const cyxwiz::Tensor& input) {
    model->SetTraining(false);
    const cyxwiz::Tensor expected = model->Forward(input);
    const auto out_shape = expected.Shape();
    const size_t rows = out_shape.front();
    const size_t width = expected.NumElements() / rows;
    const float* out = expected.ReadData<float>();
    cyxwiz::TestRoleBuilder source = [input, out_shape](cyxwiz::TrainingConfiguration&, int, const cyxwiz::TrainedRun*,
                                                        const std::function<bool()>&) {
        cyxwiz::TestRoleBatcher role;
        role.rows = std::make_shared<OneBatch>(input, cyxwiz::Tensor::Zeros(out_shape));
        return role;
    };
    cyxwiz::TestExecutor test(config, source);
    test.SetModel(model);
    test.Test(static_cast<int>(rows));
    const auto m = test.GetMetrics();
    Check(m.is_complete && m.total_samples == static_cast<int>(rows),
          name + ": Run Test runs the graph model (" + m.status_message + ")");
    if (m.regression_mode) {
        Check(m.regression_predictions.size() == rows * width, name + ": a prediction per output value");
        for (size_t i = 0; i < m.regression_predictions.size() && i < rows * width; ++i)
            Check(std::abs(m.regression_predictions[i] - out[i]) < 1e-4f, name + ": the test's output is the model's");

        // A large offset cancels in the error metrics. The optional
        // Float32 table cannot store it, even though the test succeeds.
        auto scaled = config;
        auto& transform = scaled.regression_target_transform;
        transform.enabled = transform.resolved = true;
        transform.target_columns.assign(width, "target");
        transform.offsets.assign(width, 0.0);
        transform.offsets.back() = 2.0 * (std::numeric_limits<float>::max)();
        transform.scales.assign(width, 1.0);
        cyxwiz::TestExecutor wide(scaled, source);
        wide.SetModel(model);
        wide.Test(static_cast<int>(rows));
        const auto report = wide.GetMetrics();
        Check(report.is_complete && report.total_samples == m.total_samples &&
                  report.regression_note.find("Float32") != std::string::npos &&
                  report.regression_truth.empty() && report.regression_predictions.empty() &&
                  report.regression_width == 0,
              name + ": skip the whole per-row table when restoring the last column exceeds Float32");
    } else {
        Check(m.predictions.size() == rows, name + ": a prediction per row");
        for (size_t r = 0; r < m.predictions.size() && r < rows; ++r) {
            size_t best = 0;
            for (size_t k = 1; k < width; ++k)
                if (out[r * width + k] > out[r * width + best]) best = k;
            Check(m.predictions[r] == static_cast<int>(best), name + ": the test's class is the model's argmax");
        }
    }
    std::cout << "  " << name << ": Run Test runs the graph model (" << rows << " rows)\n";
}

// Execute the exported graph against the same PyTorch oracle as training.
// One session must handle both one row and the entire asymmetric batch.
void CheckBranchOnnx(const json& c, cyxwiz::IExecutableModel& model, const std::string& suffix = {}) {
    const auto name = c.at("name").get<std::string>() + suffix;
    const auto path = std::filesystem::temp_directory_path() / ("cyxwiz_branch_" + name + ".onnx");
    cyxwiz::ModelExporter writer;
    cyxwiz::ExportOptions options;
    options.format = cyxwiz::ModelFormat::ONNX;
    options.dynamic_axes = {"input:0", "output:0"};
    std::string reason;
    const bool valid = writer.ValidateForExport(model, options.format, reason, options);
    const auto saved = writer.Export(model, nullptr, nullptr, "", path.string(), options);
#ifdef CYXWIZ_HAS_ONNX_EXPORT
    Check(valid, name + " ONNX validation: " + reason);
    Check(saved.success && saved.num_layers == static_cast<int>(model.LayerCount()),
          name + " ONNX export: " + saved.error_message);
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cyxwiz-branches");
    Ort::SessionOptions cpu;
    cpu.SetIntraOpNumThreads(1);
    cpu.SetInterOpNumThreads(1);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Session session(env, path.c_str(), cpu);
    const char* input[] = {"input"};
    const char* output[] = {"output"};
    auto shape = c.at("input").at("shape").get<std::vector<size_t>>();
    auto values = c.at("input").at("values").get<std::vector<float>>();
    auto expected = c.at("output").at("shape").get<std::vector<size_t>>();
    const auto oracle = c.at("output").at("values").get<std::vector<float>>();
    const float atol = c.at("tolerance").at("absolute").get<float>();
    const float rtol = c.at("tolerance").at("relative").get<float>();
    const size_t batch = shape.front();
    model.SetTraining(false);
    float max_error = 0;
    for (size_t rows : {size_t{1}, batch}) {
        shape.front() = rows;
        expected.front() = rows;
        const auto native = model.Forward(cyxwiz::Tensor(shape, values.data()));
        const std::vector<int64_t> dims(shape.begin(), shape.end());
        auto x = Ort::Value::CreateTensor<float>(memory, values.data(), values.size() / batch * rows,
                                                 dims.data(), dims.size());
        auto out = session.Run(Ort::RunOptions{nullptr}, input, &x, 1, output, 1);
        const auto info = out.at(0).GetTensorTypeAndShapeInfo();
        Check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
              info.GetShape() == std::vector<int64_t>(expected.begin(), expected.end()) &&
              native.Shape() == expected && native.NumElements() == oracle.size() / batch * rows,
              name + " ONNX and native shapes match PyTorch");
        const auto* ort = out[0].GetTensorData<float>();
        const auto* ref = native.ReadData<float>();
        for (size_t i = 0; i < native.NumElements(); ++i) {
            const float tolerance = atol + rtol * std::fabs(oracle[i]);
            const float error = std::fabs(ort[i] - oracle[i]);
            Check(error <= tolerance && std::fabs(ref[i] - oracle[i]) <= tolerance &&
                  std::fabs(ort[i] - ref[i]) <= atol + rtol * std::fabs(ref[i]),
                  name + " ONNX vs native vs PyTorch at " + std::to_string(i));
            max_error = std::max(max_error, error);
        }
    }
    std::cout << "  " << name << ": ONNX Runtime batch 1 and " << batch
              << " vs PyTorch max abs " << max_error << "\n";
#endif
    std::filesystem::remove(path);
#else
    Check(!valid && !saved.success && !reason.empty() && !saved.error_message.empty(),
          name + " ONNX unavailable in this build");
#endif
}

// Save / Export a graph with branches (TOFIX157): the CyxWiz package holds its
// weights and its graph, marked GraphModel. Omitting the graph is refused.
void CheckGraphModelExports(const std::string& name, cyxwiz::IExecutableModel& model) {
    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_branch_graph_export";
    std::filesystem::create_directories(dir);
    const auto path = dir / (name + ".cyxmodel");
    std::filesystem::remove(path);
    const std::string graph_json = R"({"nodes":[],"links":[],"case":")" + name + R"("})";
    cyxwiz::ModelExporter exporter;
    cyxwiz::ExportOptions options;
    options.model_name = name;
    const auto exported = exporter.ExportCyxModel(model, nullptr, nullptr, graph_json, path.string(), options);
    Check(exported.success, name + ": a graph model exports to .cyxmodel: " + exported.error_message);
    Check(exported.num_layers == static_cast<int>(model.LayerCount()), name + ": the package counts its layers");

    cyxwiz::formats::CyxModelFormat format;
    cyxwiz::ModelManifest manifest;
    std::string read_graph;
    cyxwiz::TrainingConfig config;
    std::map<std::string, std::vector<uint8_t>> weights;
    std::map<std::string, std::vector<int64_t>> shapes;
    Check(format.Extract(path.string(), manifest, read_graph, config, nullptr, weights, shapes, nullptr,
                         cyxwiz::ImportOptions{}),
          name + ": the package reads back: " + format.GetLastError());
    Check(manifest.model_type == "GraphModel" && manifest.has_graph && read_graph == graph_json,
          name + ": marked GraphModel, with its graph (" + manifest.model_type + ")");
    const auto params = model.GetParameters();
    bool same = weights.size() == params.size();
    for (const auto& [key, tensor] : params) {
        const auto found = weights.find(key);
        same = same && found != weights.end() && found->second.size() == tensor.NumBytes() &&
               std::memcmp(found->second.data(), tensor.ReadData(), tensor.NumBytes()) == 0;
    }
    Check(same, name + ": every weight is in the package, byte for byte");

    auto no_graph = options;
    no_graph.include_graph = false;
    const auto refused = exporter.ExportCyxModel(model, nullptr, nullptr, graph_json, (dir / "no_graph.cyxmodel").string(),
                                                 no_graph);
    Check(!refused.success && refused.error_message.find("needs its graph") != std::string::npos,
          name + ": without its graph the package is refused: " + refused.error_message);
    std::filesystem::remove_all(dir);
    std::cout << "  " << name << ": saved as a CyxWiz package with its graph\n";
}

// A graph with branches, written as the editor saves it (factory nodes, links
// by pin index), goes into a CyxWiz package and comes back as the same graph
// model: the same outputs for the same rows. As a layer stack the package is
// refused (it built the layers alone before, TOFIX157).
std::string EditorGraphJson(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    // The header the editor writes (the current data boundary).
    json document = gui::detail::CreateSerializedGraphDocument("1.0");
    document["nodes"] = json::array();
    document["links"] = json::array();
    const auto pin_index = [](const std::vector<gui::NodePin>& pins, int id) {
        for (size_t i = 0; i < pins.size(); ++i)
            if (pins[i].id == id) return static_cast<int>(i);
        return -1;
    };
    const auto node_of = [&](int id) -> const gui::MLNode& {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    };
    for (const auto& node : nodes)
        document["nodes"].push_back({{"id", node.id}, {"type", static_cast<int>(node.type)}, {"name", node.name},
                                     {"parameters", node.parameters}});
    for (const auto& link : links)
        document["links"].push_back({{"id", link.id}, {"from_node", link.from_node}, {"from_pin", link.from_pin},
                                     {"to_node", link.to_node}, {"to_pin", link.to_pin},
                                     {"link_type", static_cast<int>(link.type)},
                                     {"from_pin_index", pin_index(node_of(link.from_node).outputs, link.from_pin)},
                                     {"to_pin_index", pin_index(node_of(link.to_node).inputs, link.to_pin)}});
    return document.dump(4);
}

// Data Input -> Data Split -> Data Loader -> {Dense a, Dense b} -> Add -> Dense head (3) -> loss <- labels;
// SGD (the data path of the branching example graph), as the editor saves it.
std::string ResidualGraphJson(gui::NodeType loss_type, const std::string& dataset_name) {
    // The nodes get the pins the saved-graph loader gives them (the node list
    // is loaded first), then links are made between those pins.
    int next_link = 1;
    json listed = gui::detail::CreateSerializedGraphDocument("1.0");
    listed["nodes"] = json::array();
    listed["links"] = json::array();
    const auto make = [&](gui::NodeType type, const std::string& name,
                          std::map<std::string, std::string> parameters = {}) -> int {
        const int id = static_cast<int>(listed["nodes"].size()) + 1;
        listed["nodes"].push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name},
                                   {"parameters", parameters}});
        return id;
    };
    const int data = make(gui::NodeType::DataInput, "Rows", {{"dataset_name", dataset_name}, {"shape", "[8]"}});
    const int split = make(gui::NodeType::DataSplit, "Split");
    const int loader = make(gui::NodeType::DataLoader, "Loader");
    const int a = make(gui::NodeType::Dense, "Dense a", {{"units", "6"}});
    const int b = make(gui::NodeType::Dense, "Dense b", {{"units", "6"}});
    const int add = make(gui::NodeType::Add, "Add");
    const int head = make(gui::NodeType::Dense, "Head", {{"units", "3"}});
    const int loss = make(loss_type, "Loss");
    const int sgd = make(gui::NodeType::SGD, "SGD");
    cyxwiz::GraphDocument listed_document;
    std::string list_error;
    const bool listed_ok = cyxwiz::ParseGraphDocument(listed.dump(), listed_document, list_error);
    Check(listed_ok, "the node list loads: " + list_error);
    std::vector<gui::MLNode> nodes = listed_document.nodes;
    std::vector<gui::NodeLink> links;
    const auto node_of = [&](int id) -> gui::MLNode& {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    };
    const auto pin = [&](int node, bool input, gui::PinType type, int nth = 0) {
        const auto& pins = input ? node_of(node).inputs : node_of(node).outputs;
        for (const auto& p : pins)
            if (p.type == type && nth-- == 0) return p.id;
        std::string have;
        for (const auto& p : pins) have += " " + p.name + "(" + std::to_string(static_cast<int>(p.type)) + ")";
        Check(false, node_of(node).name + ": no " + (input ? "input" : "output") + " pin of type " +
                         std::to_string(static_cast<int>(type)) + "; pins:" + have);
        return -1;
    };
    const auto connect = [&](int from, gui::PinType from_type, int to, gui::PinType to_type, int to_nth = 0) {
        gui::NodeLink link;
        link.id = next_link++;
        link.from_node = from;
        link.from_pin = pin(from, false, from_type);
        link.to_node = to;
        link.to_pin = pin(to, true, to_type, to_nth);
        links.push_back(link);
    };
    // Each output of a data node to the next node's input of the same type.
    const auto pass_through = [&](int from, int to) {
        auto& inputs = node_of(to).inputs;
        std::map<gui::PinType, int> seen;
        for (const auto& out : node_of(from).outputs) {
            const int nth = seen[out.type]++;
            int match = nth;
            for (const auto& in : inputs) {
                if (in.type != out.type || match-- != 0) continue;
                gui::NodeLink link;
                link.id = next_link++;
                link.from_node = from;
                link.from_pin = out.id;
                link.to_node = to;
                link.to_pin = in.id;
                links.push_back(link);
                break;
            }
        }
    };
    pass_through(data, split);
    pass_through(split, loader);
    connect(loader, gui::PinType::Tensor, a, gui::PinType::Tensor);
    connect(loader, gui::PinType::Tensor, b, gui::PinType::Tensor);
    connect(a, gui::PinType::Tensor, add, gui::PinType::Tensor, 0);
    connect(b, gui::PinType::Tensor, add, gui::PinType::Tensor, 1);
    connect(add, gui::PinType::Tensor, head, gui::PinType::Tensor);
    connect(head, gui::PinType::Tensor, loss, gui::PinType::Tensor);
    connect(loader, gui::PinType::Labels, loss, gui::PinType::Labels);
    connect(loss, gui::PinType::Loss, sgd, gui::PinType::Loss);
    return EditorGraphJson(nodes, links);
}

void CheckGraphPackageRoundTrip() {
    const std::string graph_json = ResidualGraphJson(gui::NodeType::MSELoss, "branch_rows");

    // What Import does with the file: the shared loader, then ModelImport.
    cyxwiz::GraphDocument document;
    std::string error;
    const bool parsed = cyxwiz::ParseGraphDocument(graph_json, document, error);
    Check(parsed, "the editor-format graph parses: " + error);
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(document.nodes, document.links, true,
                                         cyxwiz::GraphCompiler::Purpose::ModelImport);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid && !config.graph_op_node_ids.empty(), "the residual graph compiles with branches");
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the residual graph builds: " + built.error_message);
    if (!built.ok()) return;
    std::shared_ptr<cyxwiz::IExecutableModel> trained(std::move(built.model));

    const size_t rows = 5, width = 8;
    std::vector<float> values(rows * width);
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(0.37f * static_cast<float>(i));
    const cyxwiz::Tensor input({rows, width}, values.data());
    trained->SetTraining(false);
    const cyxwiz::Tensor expected = trained->Forward(input);

    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_branch_graph_roundtrip";
    std::filesystem::create_directories(dir);
    const auto path = dir / "residual.cyxmodel";
    std::filesystem::remove(path);
    cyxwiz::ModelExporter exporter;
    const auto exported = exporter.ExportCyxModel(*trained, nullptr, nullptr, graph_json, path.string(),
                                                  cyxwiz::ExportOptions{});
    Check(exported.success, "the residual graph model exports: " + exported.error_message);

    cyxwiz::ModelImporter importer;
    std::shared_ptr<cyxwiz::IExecutableModel> loaded;
    const auto imported = importer.ImportExecutableModel(path.string(), loaded, cyxwiz::ImportOptions{});
    Check(imported.success && loaded, "the package imports: " + imported.error_message);
    Check(dynamic_cast<cyxwiz::GraphExecutableModel*>(loaded.get()) != nullptr, "it comes back as a graph model");
    if (loaded) {
        loaded->SetTraining(false);
        const cyxwiz::Tensor output = loaded->Forward(input);
        bool same = output.Shape() == expected.Shape();
        for (size_t i = 0; same && i < expected.NumElements(); ++i)
            same = std::abs(output.ReadData<float>()[i] - expected.ReadData<float>()[i]) < 1e-6f;
        Check(same, "the imported graph model gives the same outputs");
    }

    cyxwiz::SequentialModel stack;
    const auto as_stack = importer.ImportCyxModel(path.string(), stack, cyxwiz::ImportOptions{});
    Check(!as_stack.success && as_stack.error_message.find("graph with branches") != std::string::npos,
          "as a layer stack the package is refused: " + as_stack.error_message);

    // A package whose graph has no pin indices (an older export) is read by
    // the importer's own path: a retired node in it is refused by name there
    // too, not passed to the compiler as an unknown node.
    {
        const json pinless = {
            {"nodes", json::array({{{"id", 1}, {"type", static_cast<int>(gui::NodeType::DatasetInput)},
                                    {"name", "Old data"}, {"parameters", json::object()}}})},
            {"links", json::array()}};
        const auto old_path = dir / "pinless.cyxmodel";
        std::filesystem::remove(old_path);
        const auto old_export = exporter.ExportCyxModel(*trained, nullptr, nullptr, pinless.dump(),
                                                        old_path.string(), cyxwiz::ExportOptions{});
        Check(old_export.success, "the pinless package exports: " + old_export.error_message);
        std::shared_ptr<cyxwiz::IExecutableModel> old_loaded;
        const auto old_import = importer.ImportExecutableModel(old_path.string(), old_loaded, cyxwiz::ImportOptions{});
        Check(!old_import.success && old_import.error_message.find("Data Input node replaced") != std::string::npos,
              "a pinless graph with a Dataset Input is refused naming Data Input: " + old_import.error_message);
    }

    // A checkpoint of the graph model loads into the model its graph builds
    // (Load Checkpoint for Testing does the same): the same outputs.
    const auto saved = dir / "checkpoints" / cyxwiz::TrainingBestCheckpointName(1);
    std::filesystem::remove_all(saved);  // a checkpoint is written once: an earlier run's goes
    std::string checkpoint_error;
    cyxwiz::SGDOptimizer checkpoint_optimizer(0.1);
    cyxwiz::TrainingCheckpointState checkpoint_state;
    checkpoint_state.identity.run_id = "graph-model";
    checkpoint_state.runtime.completed_epoch = 1;
    const bool checkpoint_saved = cyxwiz::SaveTrainingCheckpoint(saved, cyxwiz::CheckpointKind::Best, *trained,
                                                                 checkpoint_optimizer, checkpoint_state, checkpoint_error);
    Check(checkpoint_saved, "a graph model's checkpoint saves: " + checkpoint_error);
    auto rebuilt = cyxwiz::BuildExecutableFromConfig(config);
    Check(rebuilt.ok(), "the graph builds again: " + rebuilt.error_message);
    if (rebuilt.ok() && checkpoint_saved) {
        const auto view = cyxwiz::OpenCheckpoint(saved, checkpoint_error);
        Check(view && view->LoadModel(*rebuilt.model, checkpoint_error),
              "the checkpoint loads into the graph model: " + checkpoint_error);
        rebuilt.model->SetTraining(false);
        const cyxwiz::Tensor output = rebuilt.model->Forward(input);
        bool same = output.Shape() == expected.Shape();
        for (size_t i = 0; same && i < expected.NumElements(); ++i)
            same = std::abs(output.ReadData<float>()[i] - expected.ReadData<float>()[i]) < 1e-6f;
        Check(same, "the graph model from the checkpoint gives the same outputs");
    }
    std::filesystem::remove_all(dir);
    std::cout << "  residual graph: exported, imported and checkpointed as the same graph model\n";
}

// Training a graph with branches with "save best checkpoint" (TOFIX157): the
// best epoch's checkpoint is written and restored when validation stops
// improving, as for a layer stack (it was skipped for graph models).
void CheckGraphTrainingKeepsBestCheckpoint() {
    constexpr const char* kDataset = "branch_train_rows";
    const size_t rows = 24;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (int f = 0; f < 8; ++f) {
        arrow::FloatBuilder builder;
        for (size_t r = 0; r < rows; ++r) (void)builder.Append(std::sin(0.3f * static_cast<float>(r * 8 + f)));
        std::shared_ptr<arrow::Array> column;
        (void)builder.Finish(&column);
        columns.push_back(column);
        fields.push_back(arrow::field("x" + std::to_string(f), arrow::float32()));
    }
    arrow::Int32Builder labels;
    for (size_t r = 0; r < rows; ++r) (void)labels.Append(static_cast<int32_t>(r % 3));
    std::shared_ptr<arrow::Array> label_column;
    (void)labels.Finish(&label_column);
    columns.push_back(label_column);
    fields.push_back(arrow::field("label", arrow::int32()));
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns),
                                                          kDataset);

    cyxwiz::GraphDocument document;
    std::string error;
    const bool parsed = cyxwiz::ParseGraphDocument(ResidualGraphJson(gui::NodeType::CrossEntropyLoss, kDataset),
                                                   document, error);
    Check(parsed, "the training graph parses: " + error);
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(document.nodes, document.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid && !config.graph_op_node_ids.empty(), "the training graph compiles with branches");

    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_branch_graph_best";
    std::filesystem::remove_all(dir);
    config.dataset_name = kDataset;
    config.epochs = 5;
    config.batch_size = 4;
    config.learning_rate = 0.0f;  // validation loss stays put: the run stops at epoch 2, restoring epoch 1
    config.validation_freq = 1;
    config.early_stopping_patience = 1;
    config.save_best_checkpoint = true;
    config.checkpoint_dir = dir.string();
    config.dataset_roles.policy.shuffle = false;  // the split in file order (it once followed config.shuffle)
    config.shuffle = false;
    config.num_workers = 0;
    config.log_interval = 0;

    cyxwiz::test::PinTrainingDevice();  // the test device, qualified, Strict
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    cyxwiz::TrainingMetrics final_metrics;
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr,
                   [&](const cyxwiz::TrainingMetrics& metrics) { final_metrics = metrics; });
    Check(final_metrics.is_complete, "the graph model trains: " + final_metrics.status_message);
    Check(!final_metrics.checkpoint_used.empty() && final_metrics.restored_checkpoint_epoch == 1 &&
              final_metrics.active_model_provenance == "restored_best_checkpoint",
          "the graph model's best checkpoint is kept and restored (" + final_metrics.active_model_provenance +
              ", epoch " + std::to_string(final_metrics.restored_checkpoint_epoch) + ")");
    Check(!final_metrics.val_loss_history.empty() &&
              final_metrics.restored_checkpoint_val_loss == final_metrics.val_loss_history.front() &&
              final_metrics.restored_checkpoint_val_accuracy == final_metrics.val_accuracy_history.front(),
          "the restored best reports its own validation figures (epoch 1's), not the last epoch's (" +
              std::to_string(final_metrics.restored_checkpoint_val_loss) + ")");

    // A second run starts from that checkpoint and leaves biases out of weight
    // decay: both work on a graph with branches, not only on a layer stack.
    const auto second_dir = std::filesystem::temp_directory_path() / "cyxwiz_branch_graph_warm";
    std::filesystem::remove_all(second_dir);
    auto warm = config;
    warm.initialize_from_checkpoint = final_metrics.checkpoint_used;
    warm.optimizer_type = gui::NodeType::AdamW;
    warm.weight_decay_exclude = "norms_biases_embeddings";
    warm.checkpoint_dir = second_dir.string();
    cyxwiz::TrainingExecutor warm_executor(warm, cyxwiz::RunBatchers::Table(dataset, "label"));
    cyxwiz::TrainingMetrics warm_metrics;
    warm_executor.Train(warm.epochs, warm.batch_size, nullptr, nullptr,
                        [&](const cyxwiz::TrainingMetrics& metrics) { warm_metrics = metrics; });
    Check(warm_metrics.is_complete, "a graph model starts from a checkpoint: " + warm_metrics.status_message);
    Check(!warm_metrics.initialized_from.empty(), "the run records the checkpoint it started from");
    std::filesystem::remove_all(second_dir);
    std::filesystem::remove_all(dir);
    std::cout << "  residual graph: training keeps and restores its best checkpoint; a second run starts from it\n";
}

// Feature importance on a graph with branches (TOFIX157): permutation and
// drop-column importance run any model's forward pass. With weights that let
// only feature 0 reach the output, feature 0 matters and the other seven are
// exactly zero.
void CheckGraphFeatureImportance() {
    cyxwiz::GraphDocument document;
    std::string error;
    const bool parsed =
        cyxwiz::ParseGraphDocument(ResidualGraphJson(gui::NodeType::MSELoss, "branch_rows"), document, error);
    Check(parsed, "the importance graph parses: " + error);
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(document.nodes, document.links, true,
                                         cyxwiz::GraphCompiler::Purpose::ModelImport);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the importance graph builds: " + built.error_message);
    if (!built.ok()) return;
    std::shared_ptr<cyxwiz::IExecutableModel> active(std::move(built.model));
    auto& model = *active;

    cyxwiz::FeatureImportanceRun run;
    const cyxwiz::ModelDecision none;
    std::promise<cyxwiz::FeatureImportanceResult> pending;
    run.Start(active, none, pending.get_future());
    run.Refresh(active, none);
    Check(run.Busy() && !run.CanExport(), "pending importance is not exportable");
    run.Invalidate();
    cyxwiz::FeatureImportanceResult success;
    success.success = true;
    pending.set_value(success);
    run.Refresh(active, none);
    Check(!run.Busy() && !run.Result(), "an edit discards a late worker result");
    std::promise<cyxwiz::FeatureImportanceResult> completed;
    run.Start(active, none, completed.get_future());
    completed.set_value(success);
    run.Refresh(active, none);
    Check(run.CanExport(), "the current model's completed ranking is exportable");
    cyxwiz::ModelDecision threshold;
    threshold.has_threshold = true;
    threshold.threshold = 0.3;
    run.Refresh(active, threshold);
    Check(!run.Result() && !run.CanExport(), "a new decision for the same model drops its ranking");
    std::promise<cyxwiz::FeatureImportanceResult> again;
    run.Start(active, threshold, again.get_future());
    again.set_value(success);
    run.Refresh(active, threshold);
    Check(run.CanExport(), "a ranking computed under the decision in use is kept");
    run.Refresh(nullptr, threshold);
    Check(!run.Result() && !run.CanExport(), "clearing the model removes its ranking");
    std::promise<cyxwiz::FeatureImportanceResult> failed;
    run.Start(active, none, failed.get_future());
    failed.set_exception(std::make_exception_ptr(std::runtime_error("analysis failed")));
    run.Refresh(active, none);
    Check(run.Result() && run.Result()->error_message == "analysis failed" && !run.CanExport(),
          "analysis errors reach the UI without a stale export");

    // Every weight 0, except one [6, 8] branch reading feature 0 and a head
    // that sums the units: the output is a multiple of feature 0.
    auto params = model.GetParameters();
    bool first_branch = true;
    for (auto& [name, tensor] : params) {
        const auto shape = tensor.Shape();
        std::vector<float> values(tensor.NumElements(), 0.0f);
        if (shape == std::vector<size_t>{6, 8} && first_branch) {
            for (size_t unit = 0; unit < 6; ++unit) values[unit * 8] = 1.0f;
            first_branch = false;
        } else if (shape == std::vector<size_t>{3, 6}) {
            std::fill(values.begin(), values.end(), 1.0f);
        }
        tensor = cyxwiz::Tensor(shape, values.data());
    }
    model.SetParameters(params);
    model.SetTraining(false);
    const cyxwiz::FeatureImportanceAnalyzer::ModelForward forward = [&model](const cyxwiz::Tensor& input) {
        return model.Forward(input);
    };

    std::vector<std::vector<double>> X(40, std::vector<double>(8));
    for (size_t r = 0; r < X.size(); ++r)
        for (size_t f = 0; f < 8; ++f) X[r][f] = std::sin(0.7 * static_cast<double>(r * 8 + f + 1));
    std::vector<double> y;
    for (const auto& row : X) y.push_back(36.0 * row[0]);  // 6 units x 6 head weights, first output
    const auto clean = forward(cyxwiz::Tensor({X.size(), 8}, std::vector<float>(X.size() * 8, 0.0f).data()));
    Check(clean.Shape() == std::vector<size_t>({X.size(), 3}), "the graph gives 3 outputs per row");

    for (int method = 0; method < 2; ++method) {
        const auto result = method == 0
            ? cyxwiz::FeatureImportanceAnalyzer::ComputePermutationImportance(forward, X, y, {}, 5, "mse")
            : cyxwiz::FeatureImportanceAnalyzer::ComputeDropColumnImportance(forward, X, y, {}, "mse");
        const std::string label = method == 0 ? "permutation" : "drop-column";
        Check(result.success, label + " importance runs on the graph model: " + result.error_message);
        bool others_zero = result.importances.size() == 8;
        for (size_t f = 1; f < result.importances.size(); ++f)
            others_zero = others_zero && std::abs(result.importances[f]) < 1e-9;
        Check(result.importances.size() == 8 && result.importances[0] > 0.0 && others_zero,
              label + ": feature 0 matters, the other seven are zero");
    }
    using Analyzer = cyxwiz::FeatureImportanceAnalyzer;
    cyxwiz::SequentialModel stack;
    stack.Add<cyxwiz::LinearModule>(2, 1, true);
    const auto weights = Analyzer::ComputeWeightImportance(stack, {"a", "b"});
    Check(weights.success && weights.ranking.size() == 2 && weights.feature_names.size() == 2,
          "weight-based ranking keeps a name for every input");
    const auto short_names = Analyzer::ComputeWeightImportance(stack, {"a"});
    Check(!short_names.success && !short_names.error_message.empty(),
          "a mismatched weight ranking is refused before display");
    Check(!Analyzer::ComputePermutationImportance(forward, X, y, {}, 0).success,
          "permutation needs a positive repeat count");
    Check(!Analyzer::ComputeDropColumnImportance(forward, X, {1}).success, "each row needs a target");
    Check(!Analyzer::ComputeDropColumnImportance(forward, {{1}, {1, 2}}, {1, 2}).success,
          "a ragged input is refused before the first forward");

    // Compare every forward input, including the seeded shuffle order and all unchanged columns.
    for (const int repeats : {0, 3}) {
        size_t calls = 0;
        bool matches = true;
        const auto inspect = [&](const cyxwiz::Tensor& input) {
            const auto* data = input.ReadData<float>();
            auto expected = X;
            if (calls > 0) {
                const size_t column = (calls - 1) / (repeats ? repeats : 1);
                std::vector<double> values;
                for (const auto& row : X) values.push_back(row.at(column));
                std::mt19937 rng(static_cast<unsigned>(calls - 1));
                cyxwiz::portable::Shuffle(values.begin(), values.end(), rng);
                for (size_t i = 0; i < expected.size(); ++i) expected[i][column] = repeats ? values[i] : 0;
            }
            for (size_t i = 0; i < X.size(); ++i)
                for (size_t j = 0; j < 8; ++j)
                    matches = matches && data[i * 8 + j] == static_cast<float>(expected[i][j]);
            ++calls;
            return cyxwiz::Tensor::Zeros({X.size(), 1});
        };
        const auto result = repeats ? Analyzer::ComputePermutationImportance(inspect, X, y, {"first"}, repeats, "mse")
                                    : Analyzer::ComputeDropColumnImportance(inspect, X, y, {"first"}, "mse");
        Check(result.success && result.feature_names.size() == 8 && matches && calls == (repeats ? 25 : 9),
              "all modified and untouched columns match the original double matrix reference");
    }
    std::cout << "  residual graph: permutation and drop-column importance find the one feature that matters\n";
}

// Padded token rows through a graph with branches (TOFIX242 2.5, gap from
// 2.5f): the walk follows the edges, so the two recurrent branches and the
// recurrent layer behind their element-wise merge read each row's length; a padded row
// gives what it gives alone. Before, a graph with branches read none and
// trained on the padding.
void CheckBranchedGraphReadsLengths() {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Tokens";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "branch_tokens"}, {"shape", "[6]"}};
    gui::MLNode loss = Node(9, gui::NodeType::MSELoss, "MSE", 0, 0);
    loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(911, gui::PinType::Loss, "Loss", false)};
    gui::MLNode sgd = Node(10, gui::NodeType::SGD, "SGD", 0, 0);
    sgd.inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
    g.nodes = {data,
               Node(3, gui::NodeType::Embedding, "Embed", 1, 1, {{"num_embeddings", "20"}, {"embedding_dim", "8"}}),
               Node(4, gui::NodeType::LSTM, "Recurrent branch", 1, 1,
                    {{"hidden_size", "4"}, {"num_layers", "1"}, {"return_sequences", "true"}}),
               Node(5, gui::NodeType::GRU, "Second branch", 1, 1,
                    {{"hidden_size", "4"}, {"num_layers", "1"}, {"return_sequences", "true"}}),
               Node(6, gui::NodeType::Add, "Merge", 2, 1),
               Node(7, gui::NodeType::LSTM, "Last step", 1, 1,
                    {{"hidden_size", "3"}, {"num_layers", "1"}, {"return_sequences", "false"}}),
               Node(8, gui::NodeType::Dense, "Head", 1, 1, {{"units", "2"}}),
               loss,
               sgd};
    g.links = {Link(1, 0, 3, 0), Link(3, 0, 4, 0), Link(3, 0, 5, 0), Link(4, 0, 6, 0), Link(5, 0, 6, 1),
               Link(6, 0, 7, 0), Link(7, 0, 8, 0), Link(8, 0, 9, 0), Link(9, 0, 10, 0)};
    gui::NodeLink labels;
    labels.id = 990; labels.from_node = 1; labels.from_pin = 112; labels.to_node = 9; labels.to_pin = 902;
    g.links.push_back(labels);

    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(g.nodes, g.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid && !config.graph_op_node_ids.empty(), "the branched token graph compiles with Add as a graph op");
    config.token_padding = cyxwiz::TokenPadding{0};  // a Text Tokenizer's table, padded with 0
    const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
    std::string reading;
    for (size_t i = 0; i < reads.size(); ++i)
        if (reads[i]) reading += (reading.empty() ? "" : ", ") + config.layers[i].name;
    Check(reading == "Recurrent branch, Second branch, Last step",
          "in a graph with branches every recurrent layer reads the lengths (got: '" + reading + "')");

    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the branched token graph builds: " + built.error_message);
    cyxwiz::IExecutableModel& model = *built.model;
    Check(model.ReadsSequenceLengths(), "the branched model routes the lengths to its recurrent layers");
    model.SetTraining(false);
    const std::vector<float> ids = {5, 7, 9, 0, 0, 0, 3, 4, 5, 6, 7, 8};
    const std::vector<int32_t> lengths = {3, 6};
    model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({2}, lengths.data(), cyxwiz::DataType::Int32), 6));
    const cyxwiz::Tensor padded = model.Forward(cyxwiz::Tensor({2, 6}, ids.data()));
    const float* y = padded.ReadData<float>();
    for (size_t row = 0; row < 2; ++row) {
        const size_t steps = static_cast<size_t>(lengths[row]);
        const std::vector<float> alone_ids(ids.begin() + row * 6, ids.begin() + row * 6 + steps);
        const cyxwiz::Tensor alone = model.Forward(cyxwiz::Tensor({1, steps}, alone_ids.data()));
        const float* a = alone.ReadData<float>();
        double worst = 0.0;
        for (size_t j = 0; j < 2; ++j) worst = (std::max)(worst, std::abs(static_cast<double>(y[row * 2 + j]) - a[j]));
        Check(worst <= 1e-5, "row " + std::to_string(row) + " (" + std::to_string(steps) +
                                 " tokens) gives through the branches what it gives alone (worst " +
                                 std::to_string(worst) + ")");
    }
    std::cout << "  padded token rows through branches read their lengths\n";
}

// Global Avg / Max Pool over padded token rows (TOFIX251 251.10a): Embedding
// -> the pool -> Dense, and two recurrent branches merged by Add -> the pool
// -> Dense. The pool reads each row's length (a padded row gives what it
// gives alone), mean + std gives the Dense twice the features (compiled
// shapes and the built model), and the reader flags pair with the built
// reader modules. Before, a global pool on a sequence was refused.
void CheckPooledTokenRows() {
    const auto graph_with = [](const std::map<std::string, std::string>& pool, gui::NodeType pool_type, bool branched) {
        Graph g;
        gui::MLNode data;
        data.id = 1;
        data.type = gui::NodeType::DataInput;
        data.name = "Tokens";
        data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
        data.parameters = {{"dataset_name", "pooled_tokens"}, {"shape", "[6]"}};
        gui::MLNode loss = Node(9, gui::NodeType::MSELoss, "MSE", 0, 0);
        loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
        loss.outputs = {Pin(911, gui::PinType::Loss, "Loss", false)};
        gui::MLNode sgd = Node(10, gui::NodeType::SGD, "SGD", 0, 0);
        sgd.inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
        g.nodes = {data, Node(3, gui::NodeType::Embedding, "Embed", 1, 1, {{"num_embeddings", "20"}, {"embedding_dim", "4"}}),
                   Node(7, pool_type, "Pool", 1, 1, pool), Node(8, gui::NodeType::Dense, "Head", 1, 1, {{"units", "2"}}),
                   loss, sgd};
        if (branched) {
            g.nodes.push_back(Node(4, gui::NodeType::LSTM, "Recurrent branch", 1, 1,
                                   {{"hidden_size", "4"}, {"num_layers", "1"}, {"return_sequences", "true"}}));
            g.nodes.push_back(Node(5, gui::NodeType::GRU, "Second branch", 1, 1,
                                   {{"hidden_size", "4"}, {"num_layers", "1"}, {"return_sequences", "true"}}));
            g.nodes.push_back(Node(6, gui::NodeType::Add, "Merge", 2, 1));
            g.links = {Link(1, 0, 3, 0), Link(3, 0, 4, 0), Link(3, 0, 5, 0), Link(4, 0, 6, 0), Link(5, 0, 6, 1),
                       Link(6, 0, 7, 0)};
        } else {
            g.links = {Link(1, 0, 3, 0), Link(3, 0, 7, 0)};
        }
        g.links.push_back(Link(7, 0, 8, 0));
        g.links.push_back(Link(8, 0, 9, 0));
        g.links.push_back(Link(9, 0, 10, 0));
        gui::NodeLink labels;
        labels.id = 991; labels.from_node = 1; labels.from_pin = 112; labels.to_node = 9; labels.to_pin = 902;
        g.links.push_back(labels);
        return g;
    };
    struct Variant {
        const char* name;
        gui::NodeType type;
        std::map<std::string, std::string> pool;
        bool branched;
        size_t width;  // what the Dense reads
    };
    const std::vector<Variant> variants = {
        {"Embedding -> Global Avg Pool (mean)", gui::NodeType::GlobalAvgPool, {{"statistics", "mean"}}, false, 4},
        {"Embedding -> Global Max Pool", gui::NodeType::GlobalMaxPool, {}, false, 4},
        {"Embedding -> Global Avg Pool (mean + std)", gui::NodeType::GlobalAvgPool, {{"statistics", "mean_std"}}, false, 8},
        {"two recurrent branches -> Add -> Global Avg Pool (mean + std)", gui::NodeType::GlobalAvgPool,
         {{"statistics", "mean_std"}}, true, 8},
        {"two recurrent branches -> Add -> Global Max Pool", gui::NodeType::GlobalMaxPool, {}, true, 4},
    };
    for (const auto& v : variants) {
        const Graph g = graph_with(v.pool, v.type, v.branched);
        cyxwiz::GraphCompiler compiler;
        auto config = compiler.Compile(g.nodes, g.links, true);
        if (!config.is_valid) PrintIssues(config);
        Check(config.is_valid, std::string(v.name) + ": compiles");
        if (!config.is_valid) continue;
        config.token_padding = cyxwiz::TokenPadding{0};
        const cyxwiz::CompiledLayer pool = LayerNamed(config, "Pool");
        const cyxwiz::CompiledLayer head = LayerNamed(config, "Head");
        Check(pool.output_shape == std::vector<size_t>{v.width} && head.input_shape == std::vector<size_t>{v.width},
              std::string(v.name) + ": the pool gives " + ShapeText(pool.output_shape) + " and the Dense reads " +
                  ShapeText(head.input_shape) + ", expected [" + std::to_string(v.width) + "]");
        const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
        size_t pool_index = 0;
        for (size_t i = 0; i < config.layers.size(); ++i)
            if (config.layers[i].name == "Pool") pool_index = i;
        Check(cyxwiz::PoolsSequenceSteps(config, pool_index) && reads.at(pool_index),
              std::string(v.name) + ": the pool pools the steps and reads the lengths");
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        Check(built.ok(), std::string(v.name) + ": builds: " + built.error_message);
        if (!built.ok()) continue;
        cyxwiz::IExecutableModel& model = *built.model;
        size_t reader_modules = 0;
        for (size_t m = 0; m < model.LayerCount(); ++m)
            if (dynamic_cast<cyxwiz::SequenceLengthReader*>(model.LayerModule(m))) ++reader_modules;
        Check(model.ReadsSequenceLengths() && reader_modules == cyxwiz::SequenceLengthReaderFlags(config).size(),
              std::string(v.name) + ": one flag per reader module (" + std::to_string(reader_modules) + "), routed");
        model.SetTraining(false);
        const std::vector<float> ids = {5, 7, 9, 0, 0, 0, 3, 4, 5, 6, 7, 8};
        const std::vector<int32_t> lengths = {3, 6};
        model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
            cyxwiz::Tensor({2}, lengths.data(), cyxwiz::DataType::Int32), 6));
        const cyxwiz::Tensor padded = model.Forward(cyxwiz::Tensor({2, 6}, ids.data()));
        const float* y = padded.ReadData<float>();
        for (size_t row = 0; row < 2; ++row) {
            const size_t steps = static_cast<size_t>(lengths[row]);
            const std::vector<float> alone_ids(ids.begin() + row * 6, ids.begin() + row * 6 + steps);
            const cyxwiz::Tensor alone = model.Forward(cyxwiz::Tensor({1, steps}, alone_ids.data()));
            const float* a = alone.ReadData<float>();
            double worst = 0.0;
            for (size_t j = 0; j < 2; ++j) worst = (std::max)(worst, std::abs(static_cast<double>(y[row * 2 + j]) - a[j]));
            Check(worst <= 1e-5, std::string(v.name) + ": row " + std::to_string(row) + " (" + std::to_string(steps) +
                                     " tokens) gives what it gives alone (worst " + std::to_string(worst) + ")");
        }
    }
    std::cout << "  global pools over padded token rows read their lengths\n";
}

void RunCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const auto graph = BuildGraph(c);
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(graph.nodes, graph.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid, name + ": the branched graph compiles");
    if (name != "fanout_residual_concat")
        Check(config.graph_op_node_ids.size() >= 1, name + ": Split runs as a graph op");

    // Every Dense sees its own branch: Split's outputs have different widths.
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        const auto weight_shape = layer.at("weight").at("shape").get<std::vector<size_t>>();
        const auto& compiled = LayerNamed(config, layer_name);
        Check(compiled.input_shape == std::vector<size_t>{weight_shape[1]},
              name + ": " + layer_name + " input " + ShapeText(compiled.input_shape) + ", PyTorch [" +
                  std::to_string(weight_shape[1]) + "]");
        Check(compiled.output_shape == std::vector<size_t>{weight_shape[0]},
              name + ": " + layer_name + " output " + ShapeText(compiled.output_shape));
    }
    Check(config.output_size == c.at("output").at("shape")[1].get<size_t>(),
          name + ": output size is the width that feeds the loss: " + std::to_string(config.output_size));

    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": ModelBuilder builds the branches: " + built.error_message);
    auto* model = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(model != nullptr, name + ": a graph executable");

    std::map<std::string, cyxwiz::Tensor> parameters;
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        size_t index = 0;
        LayerNamed(config, layer_name, &index);
        parameters["layer" + std::to_string(index) + ".weight"] = ReadTensor(layer.at("weight"));
        parameters["layer" + std::to_string(index) + ".bias"] = ReadTensor(layer.at("bias"));
    }
    model->SetParameters(parameters);
    model->SetTraining(true);

    const json& tolerance = c.at("tolerance");
    const cyxwiz::Tensor output = model->Forward(ReadTensor(c.at("input")));
    CheckClose(output, c.at("output"), tolerance, name + " forward");
    const cyxwiz::Tensor grad_input = model->Backward(ReadTensor(c.at("grad_output")));
    CheckClose(grad_input, c.at("grad_input"), tolerance, name + " input gradient");

    const auto gradients = model->GetGradients();
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        size_t index = 0;
        LayerNamed(config, layer_name, &index);
        const std::string prefix = "layer" + std::to_string(index) + ".";
        const auto weight = gradients.find(prefix + "weight");
        const auto bias = gradients.find(prefix + "bias");
        Check(weight != gradients.end() && bias != gradients.end(), name + ": gradients of " + layer_name);
        CheckClose(weight->second, layer.at("grad_weight"), tolerance, name + " " + layer_name + " weight gradient");
        CheckClose(bias->second, layer.at("grad_bias"), tolerance, name + " " + layer_name + " bias gradient");
    }
    std::cout << "  " << name << ": forward, input and layer gradients match PyTorch\n";

    if (name == "split_concat") {
        // B, A on the required pins, then A, B on one variadic pin.
        // Read just the latter pair with the oracle's original Dense C.
        // Dropping the fourth link formerly inferred width 9 instead of 12.
        Graph extra = graph;
        int node_id = 5, pin_id = 501;
        auto concat = gui::CreateGraphNode(gui::NodeType::Concatenate, "Concat", node_id, pin_id);
        Check(concat.inputs.size() == 3 && concat.inputs[2].is_variadic &&
              !concat.inputs[2].is_required && concat.outputs.size() == 1, "Concatenate Input 3+ contract");
        concat.id = 5;
        for (int i = 0; i < 3; ++i) concat.inputs[i].id = 501 + i;
        concat.outputs[0].id = 511;
        concat.parameters["dim"] = "-1";
        for (auto& node : extra.nodes)
            if (node.id == 5) node = concat;
        for (auto& link : extra.links)
            if (link.to_node == 5) link.to_pin = link.from_node == 3 ? 502 : 501;
        extra.links.push_back(Link(3, 0, 5, 2));
        extra.links.push_back(Link(4, 0, 5, 2));
        cyxwiz::GraphCompiler variadic_compiler;
        auto cfg = variadic_compiler.Compile(extra.nodes, extra.links, true);
        if (!cfg.is_valid) PrintIssues(cfg);
        size_t index = 0;
        Check(cfg.is_valid && LayerNamed(cfg, "Dense C", &index).input_shape == std::vector<size_t>{12},
              "every link on Input 3+ contributes to Concatenate's width");
        auto variadic = cyxwiz::BuildExecutableFromConfig(cfg);
        Check(variadic.ok(), "variadic Concatenate builds: " + variadic.error_message);
        auto expanded = parameters;
        const auto key = "layer" + std::to_string(index) + ".weight";
        const auto& source = parameters.at(key);
        Check(source.Shape() == std::vector<size_t>{2, 6}, "Dense C oracle dimensions");
        std::vector<float> weights(24, 0.f);
        for (size_t row = 0; row < 2; ++row)
            std::copy_n(source.ReadData<float>() + row * 6, 6, weights.data() + row * 12 + 6);
        expanded[key] = cyxwiz::Tensor({2, 12}, weights.data());
        variadic.model->SetParameters(expanded);
        CheckClose(variadic.model->Forward(ReadTensor(c.at("input"))), c.at("output"), tolerance,
                   "Input 3+ keeps link order");
        CheckBranchOnnx(c, *variadic.model, "_variadic");
#ifdef CYXWIZ_HAS_ONNX_EXPORT
        // A duplicate on a required pin cannot stand in for the other input.
        for (auto& edge : cfg.graph_plan.edges)
            if (edge.to_node_id == 5 && edge.to_pin_id == 502) edge.to_pin_id = 501;
        auto duplicate = cyxwiz::BuildExecutableFromConfig(cfg);
        Check(duplicate.ok(), "duplicate pin export fixture builds");
        std::string reason;
        cyxwiz::ModelExporter writer;
        const bool valid = writer.ValidateForExport(*duplicate.model, cyxwiz::ModelFormat::ONNX, reason, {});
        Check(!valid && reason.find("merge input") != std::string::npos,
              "ONNX rejects duplicate required merge inputs: " + reason);
#endif
    }

    // The same branches behind Data Split and Data Loader, as a graph built in
    // the Engine has them: the loader hands the batch to all three branches
    // (it stopped with "missing cached input tensor", 2026-10-15).
    if (name == "fanout_residual_concat") {
        auto through = graph;
        // Data Input -> Data Split -> Data Loader, as the Engine builds them:
        // the Data Input's one pin is a Dataset (no Tensor "Data" pin).
        for (auto& node : through.nodes) {
            if (node.id == 1) node.outputs = {Pin(113, gui::PinType::Dataset, "Dataset", false)};
        }
        gui::MLNode data_split;
        data_split.id = 20;
        data_split.type = gui::NodeType::DataSplit;
        data_split.name = "Split";
        data_split.inputs = {Pin(2001, gui::PinType::Dataset, "Training Dataset", true)};
        data_split.outputs = {Pin(2011, gui::PinType::Dataset, "Partitions", false)};
        gui::MLNode loader;
        loader.id = 21;
        loader.type = gui::NodeType::DataLoader;
        loader.name = "Loader";
        loader.inputs = {Pin(2101, gui::PinType::Dataset, "Partitions", true)};
        loader.outputs = {Pin(2111, gui::PinType::Tensor, "Data", false),
                          Pin(2112, gui::PinType::Labels, "Labels", false)};
        for (auto& link : through.links) {
            if (link.from_node == 1 && link.from_pin == 111) {
                link.from_node = loader.id;
                link.from_pin = 2111;
            } else if (link.from_node == 1 && link.from_pin == 112) {
                link.from_node = loader.id;
                link.from_pin = 2112;
            }
        }
        const auto add_link = [&](int id, int from_node, int from_pin, int to_node, int to_pin) {
            gui::NodeLink link;
            link.id = id;
            link.from_node = from_node;
            link.from_pin = from_pin;
            link.to_node = to_node;
            link.to_pin = to_pin;
            through.links.push_back(link);
        };
        add_link(2000, 1, 113, data_split.id, 2001);
        add_link(2001, data_split.id, 2011, loader.id, 2101);
        through.nodes.push_back(data_split);
        through.nodes.push_back(loader);
        cyxwiz::GraphCompiler through_compiler;
        const auto through_config = through_compiler.Compile(through.nodes, through.links, true);
        if (!through_config.is_valid) PrintIssues(through_config);
        Check(through_config.is_valid, name + ": the graph with Data Split and Data Loader compiles");
        auto through_built = cyxwiz::BuildExecutableFromConfig(through_config);
        Check(through_built.ok(), name + ": with a loader, the branches build: " + through_built.error_message);
        through_built.model->SetParameters(parameters);
        through_built.model->SetTraining(true);
        CheckClose(through_built.model->Forward(ReadTensor(c.at("input"))), c.at("output"), tolerance,
                   name + " forward through the loader");
        CheckClose(through_built.model->Backward(ReadTensor(c.at("grad_output"))), c.at("grad_input"), tolerance,
                   name + " input gradient through the loader");
        const auto through_gradients = through_built.model->GetGradients();
        for (const auto& [layer_name, layer] : c.at("layers").items()) {
            size_t index = 0;
            LayerNamed(through_config, layer_name, &index);
            const auto weight = through_gradients.find("layer" + std::to_string(index) + ".weight");
            Check(weight != through_gradients.end(), name + ": gradient of " + layer_name + " through the loader");
            CheckClose(weight->second, layer.at("grad_weight"), tolerance,
                       name + " " + layer_name + " weight gradient through the loader");
        }
        CheckBranchOnnx(c, *through_built.model, "_loader");
        std::cout << "  " << name << ": the same through a Data Loader\n";
    }

    // A merge takes its inputs in pin order, as the compiler's shapes do, not
    // in the order its links were made: reversing the links into Concatenate
    // or Batch MatMul (A x B, not B x A) changes nothing.
    if (name == "split_concat" || name == "split_bmm" || name.rfind("split_broadcast_", 0) == 0) {
        auto reversed = graph;
        std::vector<gui::NodeLink> into_concat;
        std::erase_if(reversed.links, [&](const gui::NodeLink& link) {
            if (link.to_node != 5) return false;
            into_concat.push_back(link);
            return true;
        });
        reversed.links.insert(reversed.links.end(), into_concat.rbegin(), into_concat.rend());
        cyxwiz::GraphCompiler reversed_compiler;
        const auto reversed_config = reversed_compiler.Compile(reversed.nodes, reversed.links, true);
        Check(reversed_config.is_valid, name + ": the graph with reversed merge links compiles");
        auto rebuilt = cyxwiz::BuildExecutableFromConfig(reversed_config);
        Check(rebuilt.ok(), name + ": reversed links build: " + rebuilt.error_message);
        rebuilt.model->SetParameters(parameters);
        rebuilt.model->SetTraining(true);
        CheckClose(rebuilt.model->Forward(ReadTensor(c.at("input"))), c.at("output"), tolerance,
                   name + " forward with the merge links made in reverse");
        CheckClose(rebuilt.model->Backward(ReadTensor(c.at("grad_output"))), c.at("grad_input"), tolerance,
                   name + " input gradient with the merge links made in reverse");
        CheckBranchOnnx(c, *rebuilt.model, "_reversed");
        std::cout << "  " << name << ": reversed merge links give the same result\n";
    }
    std::shared_ptr<cyxwiz::IExecutableModel> trained(std::move(built.model));
    CheckTestRunsGraphModel(name, config, trained, ReadTensor(c.at("input")));
    CheckGraphModelExports(name, *trained);
    CheckBranchOnnx(c, *trained);
}

// Several losses (TOFIX251 251.15): a trunk with a head per loss, both on the
// labels. One forward makes both predictions (the forward returns the first,
// Prediction(1) the second); one backward takes each loss's gradient times
// its weight and runs the trunk once with their sum. The losses, the total
// and every gradient match fixtures/branch_graph_pytorch.json's
// multi_head_cases; one head given alone is today's backward, bit for bit.
// Rows -> Trunk Dense -> ReLU -> Head A Dense -> MSE (weight 1) and -> Head
// B Dense -> L1 (weight `weight_b`), both on the labels, into one SGD: the
// graph with two losses (TOFIX251 251.15).
Graph TwoHeadGraph(const std::string& dataset, size_t features, const std::string& trunk_units,
                   const std::string& head_units, const std::string& weight_b) {
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Rows";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", dataset}, {"shape", "[" + std::to_string(features) + "]"}};
    const auto loss_node = [](int id, gui::NodeType type, const std::string& loss_name, const std::string& weight) {
        gui::MLNode loss = Node(id, type, loss_name, 0, 0, {{"loss_weight", weight}});
        loss.inputs = {Pin(id * 100 + 1, gui::PinType::Tensor, "Predictions", true),
                       Pin(id * 100 + 2, gui::PinType::Labels, "Targets", true)};
        loss.outputs = {Pin(id * 100 + 11, gui::PinType::Loss, "Loss", false)};
        return loss;
    };
    Graph g;
    g.nodes = {data,
               Node(3, gui::NodeType::Dense, "Trunk", 1, 1, {{"units", trunk_units}}),
               Node(4, gui::NodeType::ReLU, "ReLU", 1, 1),
               Node(5, gui::NodeType::Dense, "Head A", 1, 1, {{"units", head_units}}),
               Node(6, gui::NodeType::Dense, "Head B", 1, 1, {{"units", head_units}}),
               loss_node(9, gui::NodeType::MSELoss, "MSE", "1"),
               loss_node(12, gui::NodeType::L1Loss, "L1", weight_b),
               Node(10, gui::NodeType::SGD, "SGD", 0, 0)};
    g.nodes.back().inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
    g.links = {Link(1, 0, 3, 0), Link(3, 0, 4, 0), Link(4, 0, 5, 0), Link(4, 0, 6, 0), Link(5, 0, 9, 0),
               Link(6, 0, 12, 0), Link(1, 1, 9, 1), Link(1, 1, 12, 1), Link(9, 0, 10, 0), Link(12, 0, 10, 0)};
    return g;
}

// The run's objective on the graph with two heads (TOFIX251 251.15, design
// sections 16-17): training, its evaluation and Run Test go through
// RunObjective. Each loss's sum and the total (each loss times its weight)
// match PyTorch; one backward gives the total's gradients; a NaN in one
// loss names that loss; Run Test reports the total and each loss. One loss of
// weight 2 doubles its loss and every gradient, bit for bit.
void CheckRunObjective(const std::string& name, const json& c, const cyxwiz::TrainingConfiguration& config,
                       cyxwiz::GraphExecutableModel& model, const cyxwiz::Tensor& input,
                       const cyxwiz::Tensor& target) {
    const json& tolerance = c.at("tolerance");
    const json& losses = c.at("losses");
    const auto close = [&](float actual, float expected) {
        return std::fabs(actual - expected) <=
               tolerance.at("absolute").get<float>() + tolerance.at("relative").get<float>() * std::fabs(expected);
    };
    const auto same_bits = [](const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
        return a.Shape() == b.Shape() &&
               std::memcmp(a.ReadData<float>(), b.ReadData<float>(), a.NumElements() * sizeof(float)) == 0;
    };
    const auto first = cyxwiz::BuildLossFromConfig(config);
    cyxwiz::RunObjective objective(config, *first, nullptr);
    Check(objective.Count() == 2 && objective.At(1).weight == losses.at(1).at("weight").get<float>(),
          name + ": the objective has both losses with their weights");

    // A step as training takes it: each loss's targets (both the labels here).
    OneBatch rows(input, target);
    cyxwiz::TrainingPassBatches batches(rows, config);
    batches.Reset();
    cyxwiz::TrainingStepInput step;
    Check(batches.Next(step) && step.more_targets.size() == 1 && step.more_targets[0].targets,
          name + ": the step carries the second loss's targets");

    model.SetTraining(true);
    cyxwiz::ObjectivePass pass(objective, {}, false);
    const std::vector<cyxwiz::Tensor> heads = objective.Predictions(model, model.Forward(input));
    const std::vector<cyxwiz::Tensor> batch_losses = pass.AddStep(heads, step, true);
    pass.Read("test::ReadObjectiveLoss", "test::ReadObjectiveCounts");
    Check(close(pass.Loss(0), losses.at(0).at("value").get<float>()) &&
              close(pass.Loss(1), losses.at(1).at("value").get<float>()),
          name + ": each loss's sum matches PyTorch");
    Check(close(pass.Total(), c.at("total").get<float>()),
          name + ": the pass's total, each loss times its weight, matches PyTorch (" + std::to_string(pass.Total()) +
              ")");
    Check(close(pass.BatchTotal(batch_losses).ReadData<float>()[0], c.at("total").get<float>()),
          name + ": the batch's total on the device matches PyTorch");
    Check(pass.NonFiniteWords("the training loss").empty(), name + ": a finite pass has no non-finite words");

    // One backward of the objective: the total's gradients.
    objective.Backward(model, heads, step);
    const auto gradients = model.GetGradients();
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        size_t index = 0;
        LayerNamed(config, layer_name, &index);
        const std::string prefix = "layer" + std::to_string(index) + ".";
        CheckClose(gradients.at(prefix + "weight"), layer.at("grad_weight"), tolerance,
                   name + " " + layer_name + " weight gradient of the objective");
        CheckClose(gradients.at(prefix + "bias"), layer.at("grad_bias"), tolerance,
                   name + " " + layer_name + " bias gradient of the objective");
    }

    // A NaN in the second loss only: the words name it.
    {
        cyxwiz::ObjectivePass bad(objective, {}, false);
        std::vector<float> nan_values(heads[1].NumElements(), std::nanf(""));
        const cyxwiz::Tensor nan_head(heads[1].Shape(), nan_values.data());
        bad.AddStep({heads[0], nan_head}, step, true);
        bad.Read("test::ReadObjectiveLoss", "test::ReadObjectiveCounts");
        const std::string words = bad.NonFiniteWords("the training loss");
        Check(words == "the '" + objective.At(1).label + "' loss became NaN",
              name + ": a NaN in the second loss names it (" + words + ")");
    }

    // Run Test: the total and each loss.
    {
        model.SetTraining(false);
        const cyxwiz::Tensor kept_input = input;
        const cyxwiz::Tensor kept_target = target;
        cyxwiz::TestRoleBuilder source = [kept_input, kept_target](cyxwiz::TrainingConfiguration&, int,
                                                                   const cyxwiz::TrainedRun*,
                                                                   const std::function<bool()>&) {
            cyxwiz::TestRoleBatcher role;
            role.rows = std::make_shared<OneBatch>(kept_input, kept_target);
            return role;
        };
        cyxwiz::TestExecutor test(config, source);
        test.SetModel(std::shared_ptr<cyxwiz::IExecutableModel>(&model, [](cyxwiz::IExecutableModel*) {}));
        test.Test(static_cast<int>(input.Shape().front()));
        const auto m = test.GetMetrics();
        Check(m.is_complete, name + ": Run Test runs the graph with two losses (" + m.status_message + ")");
        Check(close(m.test_loss, c.at("total").get<float>()),
              name + ": Run Test's loss is the total (" + std::to_string(m.test_loss) + ")");
        Check(m.loss_parts.size() == 2 && close(m.loss_parts[0].loss, losses.at(0).at("value").get<float>()) &&
                  close(m.loss_parts[1].loss, losses.at(1).at("value").get<float>()) &&
                  m.loss_parts[1].label == objective.At(1).label &&
                  m.loss_parts[1].weight == objective.At(1).weight,
              name + ": Run Test reports each loss with its label and weight");
        Check(m.loss_parts_note.find("first loss") != std::string::npos,
              name + ": Run Test says the single figures are the first loss's (" + m.loss_parts_note + ")");
        model.SetTraining(true);
    }

    // One loss of weight 2: its loss and every gradient doubled, bit for bit
    // (2 x is exact); the step as BackwardStep takes it.
    {
        cyxwiz::TrainingConfiguration one = config;
        one.losses = {config.losses.front()};
        one.losses.front().weight = 2.0f;
        cyxwiz::RunObjective doubled(one, *first, nullptr);
        model.Forward(input);
        cyxwiz::BackwardStep(model, *first, model.Prediction(0), step);
        const auto alone = model.GetGradients();
        cyxwiz::ObjectivePass single(doubled, {}, false);
        const std::vector<cyxwiz::Tensor> head = doubled.Predictions(model, model.Forward(input));
        single.AddStep(head, step, true);
        single.Read("test::ReadObjectiveLoss", "test::ReadObjectiveCounts");
        Check(head.size() == 1 && single.Total() == 2.0f * single.Loss(0),
              name + ": one loss of weight 2 counts twice in the total");
        doubled.Backward(model, head, step);
        // Head B's layer: no gradient reaches it from the first loss, so it
        // has none this step (PyTorch's None: the optimizer leaves it), not
        // the one an earlier backward left in it.
        size_t head_b = 0;
        LayerNamed(config, "Head B", &head_b);
        const std::string head_b_prefix = "layer" + std::to_string(head_b) + ".";
        const auto reaches_head_b = [&](const std::map<std::string, cyxwiz::Tensor>& gradients) {
            return std::any_of(gradients.begin(), gradients.end(),
                               [&](const auto& entry) { return entry.first.rfind(head_b_prefix, 0) == 0; });
        };
        Check(!reaches_head_b(alone), name + ": a backward of the first loss alone gives Head B no gradient");
        const auto both = model.GetGradients();
        Check(!reaches_head_b(both), name + ": the weighted first loss gives Head B no gradient either");
        for (const auto& [key, value] : both) {
            Check(alone.count(key) && same_bits(value, alone.at(key) * 2.0f),
                  name + ": one loss of weight 2 doubles the gradient of " + key + ", bit for bit");
        }
        // With an L2 penalty Head B still decays, as torch's penalty over every
        // parameter decays it: SGD 0.1 and l2 0.5 leave w x (1 - 0.1 x 2 x 0.5).
        auto before = model.GetTrainableParameters();
        auto step_gradients = model.GetGradients();
        cyxwiz::SGDOptimizer sgd(0.1);
        cyxwiz::OptimizerStepSettings settings;
        settings.regularization_l2 = 0.5f;
        cyxwiz::ApplyOptimizerStep(model, sgd, step_gradients, settings);
        const auto after = model.GetTrainableParameters();
        size_t decayed = 0;
        for (const auto& [key, weight] : before) {
            if (key.rfind(head_b_prefix, 0) != 0) continue;
            ++decayed;
            const cyxwiz::Tensor want_tensor = weight * 0.9f;
            const cyxwiz::Tensor& got_tensor = after.at(key);
            const float* want = want_tensor.ReadData<float>();
            const float* got = got_tensor.ReadData<float>();
            bool near_enough = want_tensor.NumElements() == got_tensor.NumElements();
            for (size_t i = 0; near_enough && i < want_tensor.NumElements(); ++i)
                near_enough = std::fabs(want[i] - got[i]) <= 1e-6f * (1.0f + std::fabs(want[i]));
            Check(near_enough, name + ": with an L2 penalty the step decays " + key + ", which no loss reached");
        }
        Check(decayed > 0, name + ": Head B has trainable parameters to decay");
    }
}

// Training a graph with two losses (TOFIX251 251.15, design section 17).
// Every row is the same and the learning rate 0, so the model stays as built
// and every part's loss is one row's: each epoch's training and validation
// loss, and the best checkpoint's, is that row's total (MSE + 0.5 x L1), which
// the test works out from the released model. Local Debug, Smoke Run and the
// code export refuse the graph, naming its losses.
void CheckTwoLossTraining() {
    constexpr const char* kDataset = "two_loss_rows";
    constexpr size_t kRows = 16;
    constexpr size_t kFeatures = 6;
    const float row[kFeatures] = {0.5f, -1.0f, 0.25f, 2.0f, -0.75f, 1.5f};
    const float target[2] = {0.3f, -0.6f};
    std::vector<std::shared_ptr<arrow::Array>> columns;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    const auto add_column = [&](const std::string& name, float value) {
        arrow::FloatBuilder builder;
        for (size_t r = 0; r < kRows; ++r) (void)builder.Append(value);
        std::shared_ptr<arrow::Array> column;
        (void)builder.Finish(&column);
        columns.push_back(column);
        fields.push_back(arrow::field(name, arrow::float32()));
    };
    for (size_t f = 0; f < kFeatures; ++f) add_column("x" + std::to_string(f), row[f]);
    add_column("label", target[0]);
    add_column("label_1", target[1]);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns),
                                                          kDataset);

    const Graph g = TwoHeadGraph(kDataset, kFeatures, "5", "2", "0.5");
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(g.nodes, g.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid && config.losses.size() == 2, "the graph with two losses compiles for training");

    // Saved and loaded as the editor does: the optimizer's Loss pin takes
    // both links (its limit is the metadata's, not one), and the loaded graph
    // compiles with both losses.
    {
        cyxwiz::GraphDocument loaded;
        std::string load_error;
        Check(cyxwiz::ParseGraphDocument(EditorGraphJson(g.nodes, g.links), loaded, load_error),
              "the graph with two losses loads: " + load_error);
        const auto optimizer = std::find_if(loaded.nodes.begin(), loaded.nodes.end(),
                                            [](const gui::MLNode& n) { return n.type == gui::NodeType::SGD; });
        const bool unlimited = optimizer != loaded.nodes.end() && !optimizer->inputs.empty() &&
                               optimizer->inputs.front().max_connections == gui::PIN_UNLIMITED;
        const auto into_loss_pin = optimizer == loaded.nodes.end() || optimizer->inputs.empty()
                                       ? 0
                                       : std::count_if(loaded.links.begin(), loaded.links.end(),
                                                       [&](const gui::NodeLink& l) {
                                                           return l.to_pin == optimizer->inputs.front().id;
                                                       });
        Check(unlimited && into_loss_pin == 2,
              "loaded: the optimizer's Loss pin takes any number of links and keeps both (" +
                  std::to_string(into_loss_pin) + ")");
        cyxwiz::GraphCompiler reloaded_compiler;
        Check(reloaded_compiler.Compile(loaded.nodes, loaded.links, true).losses.size() == 2,
              "the loaded graph compiles with both losses");
    }

    // The readers that run one loss refuse it by name.
    const std::string names = "this graph has 2 ('" + config.losses[0].label + "', '" + config.losses[1].label + "')";
    cyxwiz::DebugExecutor debug(config);
    const cyxwiz::DebugResult debugged = debug.Run();
    Check(debugged.failure_summary.rfind("Local Debug runs one loss; " + names, 0) == 0,
          "Local Debug refuses a graph with two losses by name (" + debugged.failure_summary + ")");
    const cyxwiz::SmokeRunResult smoked = cyxwiz::SmokeRunExecutor{}.Run(config, g.nodes, g.links, "two_loss");
    Check(smoked.summary.rfind("Smoke Run runs one loss; " + names, 0) == 0,
          "Smoke Run refuses a graph with two losses by name (" + smoked.summary + ")");
    // PyTorch writes both losses (no named parts: head1, head2 in the losses'
    // order, each on the labels); the other frameworks refuse by name.
    const std::string code = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(code.find("        return v5, x  # one prediction per loss, in the losses' order\n") != std::string::npos &&
              code.find("    #         head1_pred, head2_pred = model(data)\n") != std::string::npos &&
              code.find("    #         loss = 1 * criterion_head1(head1_pred, target.view_as(head1_pred)) + 0.5 * "
                        "criterion_head2(head2_pred, target.view_as(head2_pred))\n") != std::string::npos,
          "the PyTorch export writes both losses and their weighted sum");
    const std::string keras = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::Keras).code;
    // Inside the Python string the blocked export raises: its quotes escaped.
    Check(keras.find("code export writes a graph with several losses (2: \\'MSE\\', \\'L1\\') for PyTorch only") !=
              std::string::npos,
          "the Keras export refuses a graph with two losses by name (" + keras.substr(0, 240) + ")");
    const cyxwiz::DebugTraceRecord explained =
        cyxwiz::DebugLossMetricExplainer{}.BuildTrace("two_loss", config, g.nodes, {});
    Check(!explained.issues.empty() &&
              explained.issues.front().message.rfind("The loss explanation runs one loss; " + names, 0) == 0,
          "the loss explanation refuses a graph with two losses by name (" +
              (explained.issues.empty() ? std::string("no issue") : explained.issues.front().message) + ")");

    // The readers that hold for every loss: the balanced class weights of a
    // later loss, and a change to any loss since a model trained.
    {
        cyxwiz::TrainingConfiguration classes = config;
        classes.losses[1].type = gui::NodeType::CrossEntropyLoss;
        Check(!cyxwiz::IsBalancedClassWeightRequest(classes), "no loss asks for balanced class weights");
        classes.losses[1].params["class_weight"] = "balanced";
        Check(cyxwiz::IsBalancedClassWeightRequest(classes),
              "a later Cross Entropy's balanced class weights are asked for");
        cyxwiz::TrainingConfiguration weighted = config;
        weighted.losses[1].params["loss_weight"] = "0.3";
        weighted.losses[1].weight = 0.3f;
        const std::string changed = cyxwiz::TrainedGraphChange(config, weighted);
        Check(changed == "the loss '" + config.losses[1].label +
                             "': its 'loss_weight' is now '0.3'; the model trained with '0.5'",
              "a changed weight of the second loss is named (" + changed + ")");
        cyxwiz::TrainingConfiguration fewer = config;
        fewer.losses.pop_back();
        const std::string dropped = cyxwiz::TrainedGraphChange(config, fewer);
        Check(dropped == "the graph now trains 1 loss; the model trained with 2 losses",
              "a dropped loss is named (" + dropped + ")");
        Check(cyxwiz::TrainedGraphChange(config, config).empty(), "the same losses are no change");
    }

    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_two_loss_best";
    std::filesystem::remove_all(dir);
    config.dataset_name = kDataset;
    config.epochs = 3;
    config.batch_size = 4;
    config.learning_rate = 0.0f;  // the model stays as built: the validation loss stays put, the run stops at epoch 2
    config.validation_freq = 1;
    config.early_stopping_patience = 1;
    config.save_best_checkpoint = true;
    config.checkpoint_dir = dir.string();
    config.train_ratio = 0.5f;
    config.val_ratio = 0.5f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.num_workers = 0;
    config.log_interval = 0;

    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    cyxwiz::TrainingMetrics final_metrics;
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr,
                   [&](const cyxwiz::TrainingMetrics& metrics) { final_metrics = metrics; });
    Check(final_metrics.is_complete, "the graph with two losses trains: " + final_metrics.status_message);
    std::unique_ptr<cyxwiz::IExecutableModel> model = executor.ReleaseModel();
    Check(model && model->HeadCount() == 2, "the trained model has both heads");
    if (!model || model->HeadCount() != 2) return;
    {
        cyxwiz::ExplainRequest request;
        request.sample.assign(row, row + kFeatures);
        const cyxwiz::ExplainOutcome outcome = cyxwiz::ExplainSample(*model, config, request);
        Check(!outcome.ok && outcome.error.rfind("Explain runs one loss; " + names, 0) == 0,
              "Explain refuses a graph with two losses by name (" + outcome.error + ")");
    }

    // One row's total, from the model: MSE over Head A + 0.5 x L1 over Head B.
    model->SetTraining(false);
    const cyxwiz::Tensor one_row({1, kFeatures}, row);
    const cyxwiz::Tensor head_a = model->Forward(one_row);
    const cyxwiz::Tensor head_b = model->Prediction(1);
    double mse = 0.0, l1 = 0.0;
    for (size_t i = 0; i < 2; ++i) {
        const double a = head_a.ReadData<float>()[i] - target[i];
        const double b = head_b.ReadData<float>()[i] - target[i];
        mse += a * a / 2.0;
        l1 += std::fabs(b) / 2.0;
    }
    const float expected = static_cast<float>(mse + 0.5 * l1);
    const auto close = [expected](float actual) { return std::fabs(actual - expected) <= 1e-6f + 1e-5f * expected; };
    Check(l1 > 1e-4, "the second loss counts in the total");
    Check(!final_metrics.loss_history.empty() && close(final_metrics.loss_history.front()),
          "the training loss is the total, each loss times its weight (" +
              (final_metrics.loss_history.empty() ? std::string("none") : std::to_string(final_metrics.loss_history.front())) +
              ", expected " + std::to_string(expected) + ")");
    Check(!final_metrics.val_loss_history.empty() && close(final_metrics.val_loss_history.front()),
          "the validation loss is the total (" +
              (final_metrics.val_loss_history.empty() ? std::string("none")
                                                      : std::to_string(final_metrics.val_loss_history.front())) +
              ", expected " + std::to_string(expected) + ")");
    Check(final_metrics.val_loss_history.size() == 2 && final_metrics.restored_checkpoint_epoch == 1 &&
              close(final_metrics.restored_checkpoint_val_loss),
          "early stopping and the best checkpoint follow the total (stopped after " +
              std::to_string(final_metrics.val_loss_history.size()) + " epochs, best epoch " +
              std::to_string(final_metrics.restored_checkpoint_epoch) + ")");
    std::filesystem::remove_all(dir);
    std::cout << "  two losses: training, validation and the best checkpoint read the total; Local Debug, Smoke "
                 "Run and the code export refuse by name\n";
}

// A run with two losses stopped inside an epoch and resumed (TOFIX251
// 251.15, design section 18): the checkpoint keeps every loss's sums and the
// plan's losses, so the resumed run's training and validation losses are the
// uninterrupted run's, bit for bit.
void CheckTwoLossResume() {
    constexpr const char* kDataset = "two_loss_resume_rows";
    constexpr size_t kRows = 16;
    constexpr size_t kFeatures = 6;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    const auto add_column = [&](const std::string& name, const std::function<float(size_t)>& value) {
        arrow::FloatBuilder builder;
        for (size_t r = 0; r < kRows; ++r) (void)builder.Append(value(r));
        std::shared_ptr<arrow::Array> column;
        (void)builder.Finish(&column);
        columns.push_back(column);
        fields.push_back(arrow::field(name, arrow::float32()));
    };
    for (size_t f = 0; f < kFeatures; ++f)
        add_column("x" + std::to_string(f), [f](size_t r) { return std::sin(0.37f * static_cast<float>(r * 7 + f)); });
    add_column("label", [](size_t r) { return std::cos(0.5f * static_cast<float>(r)); });
    add_column("label_1", [](size_t r) { return 0.25f * static_cast<float>(r % 4) - 0.4f; });
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns),
                                                          kDataset);

    const Graph g = TwoHeadGraph(kDataset, kFeatures, "5", "2", "0.5");
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(g.nodes, g.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid && config.losses.size() == 2, "the graph with two losses compiles for a resume");
    config.dataset_name = kDataset;
    config.epochs = 2;
    config.batch_size = 4;
    config.learning_rate = 0.05f;
    config.validation_freq = 1;
    config.save_best_checkpoint = false;
    config.has_data_split = true;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.model_seed = 3;
    config.dataloader_seed = 5;
    config.num_workers = 0;
    config.log_interval = 0;

    const auto work = std::filesystem::temp_directory_path() / "cyxwiz_two_loss_resume";
    std::filesystem::remove_all(work);
    cyxwiz::test::PinTrainingDevice();
    // Never interrupted; a resume checkpoint every 2 optimizer steps (inside
    // the epochs of 3 batches).
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    straight.SetRunFolder(work / "run");
    straight.EnableResumeCheckpoints({"two_loss"}, 100, 2);
    cyxwiz::TrainingMetrics a;
    straight.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { a = m; });
    Check(a.terminal_status == "completed" && a.loss_history.size() == 2,
          "the run with two losses trains two epochs (" + a.terminal_status + ": " + a.terminal_reason + ")");
    // Each loss's own value per epoch (the Dashboard's lines): the total is
    // the first plus 0.5 x the second, bit for bit, in training and validation.
    {
        const auto& h = a.loss_histories;
        bool sums = h.size() == 2 && h[0].train.size() == a.loss_history.size() &&
                    h[1].train.size() == a.loss_history.size() && h[0].val.size() == a.val_loss_history.size() &&
                    h[1].val.size() == a.val_loss_history.size();
        for (size_t e = 0; sums && e < a.loss_history.size(); ++e)
            sums = h[0].train[e] + 0.5f * h[1].train[e] == a.loss_history[e];
        for (size_t e = 0; sums && e < a.val_loss_history.size(); ++e)
            sums = h[0].val[e] + 0.5f * h[1].val[e] == a.val_loss_history[e];
        Check(sums && !a.val_loss_history.empty(),
              "each loss's training and validation per epoch, their weighted sum the total (" +
                  std::to_string(h.size()) + " losses)");
    }

    // The checkpoint taken inside epoch 2.
    std::optional<std::filesystem::path> inside;
    if (std::filesystem::exists(work / "run"))
        for (const auto& entry : std::filesystem::directory_iterator(work / "run")) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("resume-0002-", 0) == 0 && name != cyxwiz::TrainingResumeCheckpointName(2, 0))
                inside = entry.path();
        }
    Check(inside.has_value(), "a resume checkpoint is taken inside epoch 2");
    if (!inside) return;
    {
        const auto runtime = nlohmann::json::parse(std::ifstream(*inside / "runtime.json"));
        const auto& plan = runtime.at("plan");
        Check(plan.contains("losses") && plan.at("losses").size() == 2 &&
                  plan.at("losses")[0].at("node_id") == 9 && plan.at("losses")[1].at("node_id") == 12 &&
                  plan.at("losses")[1].at("label") == config.losses[1].label &&
                  plan.at("losses")[1].at("weight") == 0.5 && plan.at("loss").at("type") == plan.at("losses")[0].at("name"),
              "the run plan keeps both losses by node, label and weight; its loss is the first's: " + plan.dump());
        Check(runtime.at("in_epoch").contains("loss_sums") && runtime.at("in_epoch").at("loss_sums").size() == 1,
              "the checkpoint keeps the second loss's sums");
        const auto& histories = runtime.at("histories");
        Check(histories.contains("losses") && histories.at("losses").size() == 2 &&
                  histories.at("losses")[1].at("train").size() == 1 &&
                  histories.at("losses")[1].at("train")[0].get<float>() == a.loss_histories.at(1).train.at(0),
              "the checkpoint keeps each loss's histories (epoch 1's): " + histories.dump());
    }

    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    resumed.EnableResumeCheckpoints({"two_loss"}, 100, 2);
    resumed.SetResumeFrom(*inside);
    cyxwiz::TrainingMetrics b;
    resumed.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { b = m; });
    Check(b.terminal_status == "completed", "the resumed run completes (" + b.terminal_status + ": " +
                                                b.terminal_reason + ")");
    Check(b.loss_histories == a.loss_histories,
          "the resumed run's histories of each loss, epoch 1 restored, are the uninterrupted run's, bit for bit");
    Check(b.loss_history == a.loss_history && b.val_loss_history == a.val_loss_history,
          "the resumed run's training and validation totals are the uninterrupted run's, bit for bit (" +
              (b.loss_history.empty() ? std::string("none") : std::to_string(b.loss_history.back())) + " vs " +
              (a.loss_history.empty() ? std::string("none") : std::to_string(a.loss_history.back())) + ")");

    // The same checkpoint under another weight of the second loss: named.
    {
        Graph heavier = TwoHeadGraph(kDataset, kFeatures, "5", "2", "0.25");
        // The run's settings, the second loss's weight aside.
        cyxwiz::TrainingConfiguration other = config;
        other.losses = compiler.Compile(heavier.nodes, heavier.links, true).losses;
        other.loss_params = other.losses.front().params;
        cyxwiz::TrainingExecutor reweighted(other, cyxwiz::RunBatchers::Table(dataset, "label"));
        reweighted.EnableResumeCheckpoints({"two_loss"}, 100, 2);
        reweighted.SetResumeFrom(*inside);
        try {
            reweighted.Train(other.epochs, other.batch_size, nullptr, nullptr, nullptr);
        } catch (const std::exception&) {
            // a refused resume records why (GetMetrics)
        }
        const auto m = reweighted.GetMetrics();
        Check(m.terminal_status == "failed" &&
                  m.terminal_reason.find("the loss '" + other.losses[1].label +
                                         "' has weight 0.25; the checkpoint's run trained with 0.5") != std::string::npos,
              "a resume under another weight names it (" + m.terminal_status + ": " + m.terminal_reason + ")");
    }
    std::filesystem::remove_all(work);
    std::cout << "  two losses: a run resumed inside an epoch ends as the uninterrupted run; a changed weight is "
                 "named\n";
}

void RunMultiHeadCase(const json& c) {
    const std::string name = c.at("name").get<std::string>();
    const json& tolerance = c.at("tolerance");
    const auto units = [&](const char* layer) {
        return std::to_string(c.at("layers").at(layer).at("bias").at("shape")[0].get<size_t>());
    };
    const auto input_shape = c.at("input").at("shape").get<std::vector<size_t>>();
    const json& losses = c.at("losses");
    const Graph g = TwoHeadGraph("branch_rows", input_shape[1], units("Trunk"), units("Head A"),
                                 std::to_string(losses.at(1).at("weight").get<float>()));
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(g.nodes, g.links, true);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid, name + ": the graph with two losses compiles");
    Check(config.losses.size() == 2 && config.graph_plan.heads.size() == 2, name + ": two losses, two heads");

    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), name + ": ModelBuilder builds the heads: " + built.error_message);
    auto* model = dynamic_cast<cyxwiz::GraphExecutableModel*>(built.model.get());
    Check(model != nullptr && model->HeadCount() == 2, name + ": a graph executable with two heads");
    std::map<std::string, cyxwiz::Tensor> parameters;
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        size_t index = 0;
        LayerNamed(config, layer_name, &index);
        parameters["layer" + std::to_string(index) + ".weight"] = ReadTensor(layer.at("weight"));
        parameters["layer" + std::to_string(index) + ".bias"] = ReadTensor(layer.at("bias"));
    }
    model->SetParameters(parameters);
    model->SetTraining(true);

    const cyxwiz::Tensor input = ReadTensor(c.at("input"));
    const cyxwiz::Tensor target = ReadTensor(c.at("target"));
    const cyxwiz::Tensor prediction_a = model->Forward(input);
    const cyxwiz::Tensor prediction_b = model->Prediction(1);
    CheckClose(prediction_a, c.at("predictions").at("Head A"), tolerance, name + " Head A's prediction");
    CheckClose(model->Prediction(0), c.at("predictions").at("Head A"), tolerance,
               name + " Prediction(0) is the forward's output");
    CheckClose(prediction_b, c.at("predictions").at("Head B"), tolerance, name + " Head B's prediction");

    cyxwiz::MSELoss mse;
    cyxwiz::L1Loss l1;
    const float weight_b = losses.at(1).at("weight").get<float>();
    const float loss_a = mse.Forward(prediction_a, target).ReadData<float>()[0];
    const float loss_b = l1.Forward(prediction_b, target).ReadData<float>()[0];
    const auto close = [&](float actual, float expected) {
        return std::fabs(actual - expected) <=
               tolerance.at("absolute").get<float>() + tolerance.at("relative").get<float>() * std::fabs(expected);
    };
    Check(close(loss_a, losses.at(0).at("value").get<float>()) && close(loss_b, losses.at(1).at("value").get<float>()),
          name + ": each loss matches PyTorch");
    Check(close(loss_a + weight_b * loss_b, c.at("total").get<float>()),
          name + ": the total, MSE + " + std::to_string(weight_b) + " x L1, matches PyTorch");

    const cyxwiz::Tensor grad_a = mse.Backward(prediction_a, target);
    const cyxwiz::Tensor grad_b = l1.Backward(prediction_b, target) * weight_b;
    CheckClose(model->BackwardHeads({grad_a, grad_b}), c.at("grad_input"), tolerance, name + " input gradient");
    const auto gradients = model->GetGradients();
    for (const auto& [layer_name, layer] : c.at("layers").items()) {
        size_t index = 0;
        LayerNamed(config, layer_name, &index);
        const std::string prefix = "layer" + std::to_string(index) + ".";
        CheckClose(gradients.at(prefix + "weight"), layer.at("grad_weight"), tolerance,
                   name + " " + layer_name + " weight gradient of the total");
        CheckClose(gradients.at(prefix + "bias"), layer.at("grad_bias"), tolerance,
                   name + " " + layer_name + " bias gradient of the total");
    }

    // One head alone: Backward(g), BackwardHeads({g}) and BackwardHeads({g,
    // none}) give the same input and layer gradients, bit for bit.
    const auto same_bits = [](const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
        return a.Shape() == b.Shape() &&
               std::memcmp(a.ReadData<float>(), b.ReadData<float>(), a.NumElements() * sizeof(float)) == 0;
    };
    model->Forward(input);
    const cyxwiz::Tensor alone = model->Backward(grad_a);
    const auto alone_gradients = model->GetGradients();
    for (const std::vector<cyxwiz::Tensor>& given :
         {std::vector<cyxwiz::Tensor>{grad_a}, std::vector<cyxwiz::Tensor>{grad_a, cyxwiz::Tensor{}}}) {
        model->Forward(input);
        Check(same_bits(model->BackwardHeads(given), alone), name + ": one head's input gradient, bit for bit");
        for (const auto& [key, value] : model->GetGradients()) {
            Check(alone_gradients.count(key) && same_bits(value, alone_gradients.at(key)),
                  name + ": one head's gradient of " + key + ", bit for bit");
        }
    }
    CheckRunObjective(name, c, config, *model, input, target);
    std::cout << "  " << name << ": both predictions, the losses, the total and its gradients match PyTorch\n";
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "branch_graph_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return std::filesystem::path(CYXWIZ_BRANCH_GRAPH_FIXTURE);
}

}  // namespace

// One table for the steps and the lengths (TOFIX251 251.10a R10a-1): through
// every node type (and the settings that change what it gives), a layer that
// passes a sequence's steps on passes the padded rows' lengths too. No
// layer passes the lengths and not the steps; and a pool over steps that the
// lengths do not reach in a run that has them gets a Compile warning naming
// the layer where they stopped. The rule is read per layer in its model
// (SequenceStepRuleAt, TOFIX251 251.10d): each type is checked after an
// Embedding and again inside a Conv1D section, where a Batch Norm keeps the
// steps and the lengths (each channel over the rows' real steps) and the pool
// closing the section reads them through it.
// A merge that broadcasts takes the lengths of the inputs that have every
// step: an input of 1 step (a window over all of them) passes none on, so a
// layer after the merge reads no lengths that belong to another axis.
// Tokens -> Embed [6, 8] -> Split on the steps 1 | 5 (no lengths after it),
// and Embed -> Window [1, 8] (lengths kept); Add [5, 8] -> Recurrent.
void CheckBroadcastMergeLengths() {
    cyxwiz::TrainingConfiguration config;
    config.token_padding = cyxwiz::TokenPadding{0};
    const auto layer = [](int node_id, gui::NodeType type, const char* name, std::vector<size_t> output,
                          std::map<std::string, std::string> parameters = {}) {
        cyxwiz::CompiledLayer compiled;
        compiled.node_id = node_id;
        compiled.type = type;
        compiled.name = name;
        compiled.output_shape = std::move(output);
        compiled.parameters = std::move(parameters);
        return compiled;
    };
    config.layers = {layer(3, gui::NodeType::Embedding, "Embed", {6, 8}),
                     layer(5, gui::NodeType::MaxPool1D, "Window", {1, 8}),
                     layer(7, gui::NodeType::LSTM, "Recurrent", {5, 4}, {{"return_sequences", "true"}})};
    config.graph_op_node_ids = {4, 6};
    config.graph_op_output_shapes[4] = {{1, 8}, {5, 8}};
    config.graph_op_output_shapes[6] = {{5, 8}};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    const auto node = [](int id, gui::NodeType type, std::vector<int> in, std::vector<int> out,
                         std::map<std::string, std::string> parameters = {}) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.input_pin_ids = std::move(in);
        compiled.output_pin_ids = std::move(out);
        compiled.parameters = std::move(parameters);
        return compiled;
    };
    plan.nodes = {node(1, gui::NodeType::DataInput, {}, {111}), node(3, gui::NodeType::Embedding, {301}, {311}),
                  node(4, gui::NodeType::Split, {401}, {411, 412}, {{"dim", "1"}, {"split_size", "1"}}),
                  node(5, gui::NodeType::MaxPool1D, {501}, {511}), node(6, gui::NodeType::Add, {601, 602}, {611}),
                  node(7, gui::NodeType::LSTM, {701}, {711})};
    plan.edges = {{1, 111, 3, 301}, {3, 311, 4, 401}, {3, 311, 5, 501},
                  {4, 412, 6, 601}, {5, 511, 6, 602}, {6, 611, 7, 701}};
    Check(cyxwiz::LayersReadingSequenceLengths(config).at(1),
          "the window over every step keeps the lengths (the walk reaches it)");
    Check(!cyxwiz::LayersReadingSequenceLengths(config).at(2),
          "an Add that broadcasts a 1-step input over 5 steps passes none of its lengths on");
    // The same window giving all 5 steps: its lengths are the merge's.
    config.layers[1].output_shape = {5, 8};
    Check(cyxwiz::LayersReadingSequenceLengths(config).at(2),
          "an Add of two 5-step inputs passes the lengths of the one that has them");
    std::cout << "  a broadcasting merge takes the lengths of its inputs with every step\n";
}

// Per-part lengths at run time (TOFIX251 251.13): a model whose reader
// modules are routed to two parts of a batch with named parts. The step gives
// each module its own part's lengths, found by name (the batch's parts here
// lie in another order, text, speaker, durations, audio, than the compiled
// ones, text, speaker, audio, durations); a module routed to
// the audio never gets the text's; a part the batch gives no lengths gives
// none; the one-input form reaches the modules of input 0 only.
class LengthsSeen final : public cyxwiz::Module, public cyxwiz::SequenceLengthReader {
public:
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& grad_output) override { return grad_output; }
    std::string GetName() const override { return "LengthsSeen"; }
    void SetSequenceLengths(std::shared_ptr<const cyxwiz::SequenceLengths> lengths) override {
        seen = std::move(lengths);
        ++given;
    }
    std::shared_ptr<const cyxwiz::SequenceLengths> seen;
    int given = 0;
};

class PlainModule final : public cyxwiz::Module {
public:
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& grad_output) override { return grad_output; }
    std::string GetName() const override { return "Plain"; }
};

class ModulesOnly final : public cyxwiz::IExecutableModel {
public:
    std::vector<std::unique_ptr<cyxwiz::Module>> modules;
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    // The step's named forward (TOFIX251 251.13): the lengths are what is seen.
    cyxwiz::Tensor ForwardFields(const cyxwiz::Batch&) override { return {}; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& grad_output) override { return grad_output; }
    void StopAfterNode(std::optional<int>) override {}
    void SetTraining(bool) override {}
    std::map<std::string, cyxwiz::Tensor> GetParameters() override { return {}; }
    void SetParameters(const std::map<std::string, cyxwiz::Tensor>&) override {}
    std::map<std::string, cyxwiz::Tensor> GetGradients() override { return {}; }
    void UpdateParameters(cyxwiz::Optimizer*) override {}
    std::vector<cyxwiz::ModelStateEntry> GetState() override { return {}; }
    size_t LayerCount() const override { return modules.size(); }
    cyxwiz::Module* LayerModule(size_t index) override { return modules.at(index).get(); }
};

void CheckLengthsPerPartAtRunTime() {
    // The Data Input (1): text pin 12, speaker 13, audio 14, durations 15
    // (unwired); text -> Text LSTM (2), audio -> Mel (3, a data step) ->
    // Audio LSTM (4).
    cyxwiz::TrainingConfiguration config;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.input_shape = {7, 4};
    const auto part = [](const char* name, int pin, cyxwiz::FieldRole role, bool padded) {
        cyxwiz::CompiledFieldPin field;
        field.name = name;
        const std::string part = name;
        field.type = part == "text" ? cyxwiz::kTextType : part == "speaker" ? cyxwiz::kCategoryType : part == "audio" ? cyxwiz::kSoundType : cyxwiz::kNumberListType;
        field.pin_id = pin;
        field.role = role;
        field.lengths_padded = padded;
        return field;
    };
    config.fields = {part("text", 12, cyxwiz::FieldRole::Input, true),
                     part("speaker", 13, cyxwiz::FieldRole::Unwired, false),
                     part("audio", 14, cyxwiz::FieldRole::Input, true),
                     part("durations", 15, cyxwiz::FieldRole::Unwired, true)};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.field_pins = config.fields;
    plan.field_node_id = 1;
    const auto plan_node = [](int id, gui::NodeType type, std::vector<int> in, std::vector<int> out) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.input_pin_ids = std::move(in);
        compiled.output_pin_ids = std::move(out);
        compiled.parameters = {{"return_sequences", "true"}};
        return compiled;
    };
    plan.nodes = {plan_node(1, gui::NodeType::DataInput, {}, {11, 12, 13, 14, 15}),
                  plan_node(2, gui::NodeType::LSTM, {21}, {25}), plan_node(3, gui::NodeType::MelSpectrogram, {31}, {35}),
                  plan_node(4, gui::NodeType::LSTM, {41}, {45})};
    plan.edges = {{1, 12, 2, 21}, {1, 14, 3, 31}, {3, 35, 4, 41}};
    for (const auto& [id, name] : {std::pair{2, "Text LSTM"}, std::pair{4, "Audio LSTM"}}) {
        cyxwiz::CompiledLayer layer;
        layer.node_id = id;
        layer.type = gui::NodeType::LSTM;
        layer.name = name;
        layer.parameters = {{"return_sequences", "true"}};
        layer.output_shape = {7, 4};
        config.layers.push_back(layer);
    }

    // Module 0 takes no lengths; modules 1 and 2 are the two LSTMs' readers.
    ModulesOnly model;
    model.modules.push_back(std::make_unique<PlainModule>());
    model.modules.push_back(std::make_unique<LengthsSeen>());
    model.modules.push_back(std::make_unique<LengthsSeen>());
    auto& text_reader = static_cast<LengthsSeen&>(*model.modules[1]);
    auto& audio_reader = static_cast<LengthsSeen&>(*model.modules[2]);
    cyxwiz::RouteSequenceLengths(model, config);
    Check(model.ReadsSequenceLengths() && !model.TokenPadId(),
          "the model routes the lengths, with no pad id (each part's come with the batch)");

    const auto ints = [](std::vector<int32_t> values) {
        return cyxwiz::Tensor({values.size()}, values.data(), cyxwiz::DataType::Int32);
    };
    const auto read = [](const cyxwiz::SequenceLengths& lengths) {
        const cyxwiz::Tensor host = lengths.Lengths();
        const int32_t* values = host.ReadData<int32_t>();
        return std::vector<int32_t>(values, values + lengths.Batch());
    };
    const std::vector<float> text_ids(2 * 5, 1.0f), audio(2 * 7 * 4, 0.5f), durations(2 * 5, 2.0f);
    const std::vector<float> speakers = {0.0f, 1.0f};
    cyxwiz::Batch batch;
    batch.size = 2;
    batch.fields = {{"text", cyxwiz::Tensor({2, 5}, text_ids.data()), ints({5, 3})},
                    {"speaker", cyxwiz::Tensor({2}, speakers.data()), cyxwiz::Tensor()},
                    {"durations", cyxwiz::Tensor({2, 5}, durations.data()), ints({5, 3})},
                    {"audio", cyxwiz::Tensor({2, 7, 4}, audio.data()), ints({7, 2})}};
    cyxwiz::TrainingStepInput step;
    step.batch = &batch;
    step.size = 2;
    cyxwiz::ForwardStep(model, config, step);
    Check(text_reader.seen && text_reader.seen->MaxLength() == 5 && read(*text_reader.seen) == std::vector<int32_t>{5, 3},
          "the text's LSTM gets the text's lengths (5 steps; 5 and 3)");
    Check(audio_reader.seen && audio_reader.seen->MaxLength() == 7 &&
              read(*audio_reader.seen) == std::vector<int32_t>{7, 2},
          "the audio's LSTM gets the audio's (7 frames; 7 and 2), found by name, not the text's or the durations'");
    Check(text_reader.given == 1 && audio_reader.given == 1, "each module is given its part's lengths once a step");

    // The audio given without lengths: its module gets none.
    batch.fields[3].lengths = cyxwiz::Tensor();
    cyxwiz::ForwardStep(model, config, step);
    Check(!audio_reader.seen && text_reader.seen && text_reader.seen->MaxLength() == 5,
          "a part the batch gives no lengths gives its modules none");

    // The one-input form gives input 0's lengths: the audio's module keeps none.
    model.SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(ints({4, 4}), 4));
    Check(text_reader.seen && text_reader.seen->MaxLength() == 4 && !audio_reader.seen,
          "the one-input form reaches the modules of input 0 only");
    std::cout << "  each part's lengths reach the modules routed to it\n";
}

// One batch with named parts: what Run Test reads from a table of recordings
// (TOFIX251 251.13).
class OneNamedBatch final : public cyxwiz::IBatcher {
public:
    explicit OneNamedBatch(cyxwiz::Batch batch) : batch_(std::move(batch)) {}
    cyxwiz::Batch GetNextBatch() override {
        if (done_) return cyxwiz::Batch{};
        done_ = true;
        return batch_;
    }
    void Reset() override { done_ = false; }
    bool IsEpochComplete() const override { return done_; }
    size_t GetNumBatches() const override { return 1; }
    size_t GetNumSamples() const override { return batch_.size; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    cyxwiz::Batch batch_;
    bool done_ = false;
};

// Run Test on a graph that reads named parts (ruling Q6): the pass's loss is
// reported, its rows are counted but no per-row result is kept, and the
// result says so. text (pin 12) -> Dense (2) -> Cross Entropy (4), the
// speaker (pin 13) its targets.
void CheckRunTestOnNamedParts() {
    cyxwiz::TrainingConfiguration config;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.input_size = 3;
    config.output_size = 3;
    config.input_shape = {3};
    cyxwiz::CompiledFieldPin text, speaker;
    text.name = "text";
    text.type = cyxwiz::kTextType;
    text.pin_id = 12;
    text.role = cyxwiz::FieldRole::Input;
    speaker.name = "speaker";
    speaker.type = cyxwiz::kCategoryType;
    speaker.pin_id = 13;
    speaker.role = cyxwiz::FieldRole::Target;
    speaker.dtype = cyxwiz::DataType::Int64;
    config.fields = {text, speaker};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.heads = {{4, 41, 42, 43}};
    plan.optimizer_node_id = 5;
    plan.field_pins = config.fields;
    plan.field_node_id = 1;
    const auto plan_node = [](int id, gui::NodeType type, std::vector<int> in, std::vector<int> out) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.input_pin_ids = std::move(in);
        compiled.output_pin_ids = std::move(out);
        return compiled;
    };
    plan.nodes = {plan_node(1, gui::NodeType::DataInput, {}, {11, 12, 13}),
                  plan_node(2, gui::NodeType::Dense, {21}, {22}),
                  plan_node(4, gui::NodeType::CrossEntropyLoss, {41, 42}, {43}),
                  plan_node(5, gui::NodeType::SGD, {51}, {})};
    plan.edges = {{1, 12, 2, 21}, {2, 22, 4, 41}, {1, 13, 4, 42}, {4, 43, 5, 51}};
    cyxwiz::CompiledLayer dense;
    dense.node_id = 2;
    dense.type = gui::NodeType::Dense;
    dense.name = "Dense";
    dense.parameters = {{"units", "3"}};
    dense.input_shape = {3};
    dense.output_shape = {3};
    config.layers = {dense};
    cyxwiz::BuiltExecutableModel built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "text -> Dense -> Cross Entropy on named pins builds: " + built.error_message);
    std::shared_ptr<cyxwiz::IExecutableModel> model = std::move(built.model);

    const std::vector<float> rows = {0.5f, -1.0f, 2.0f, 1.0f, 0.0f, -0.5f};
    const std::vector<int64_t> speakers = {0, 2};
    cyxwiz::Batch batch;
    batch.size = 2;
    batch.fields = {{"text", cyxwiz::Tensor(std::vector<size_t>{2, 3}, rows.data()), cyxwiz::Tensor()},
                    {"speaker", cyxwiz::Tensor(std::vector<size_t>{2}, speakers.data(), cyxwiz::DataType::Int64),
                     cyxwiz::Tensor()}};
    cyxwiz::TestRoleBuilder source = [batch](cyxwiz::TrainingConfiguration&, int, const cyxwiz::TrainedRun*,
                                             const std::function<bool()>&) {
        cyxwiz::TestRoleBatcher role;
        role.rows = std::make_shared<OneNamedBatch>(batch);
        return role;
    };
    cyxwiz::TestExecutor test(config, source);
    test.SetModel(model);
    test.Test(2);
    const auto m = test.GetMetrics();
    Check(m.is_complete && m.total_samples == 2, "Run Test on named parts completes over both rows (" +
                                                     m.status_message + ")");
    Check(std::isfinite(m.test_loss) && m.test_loss > 0.0f, "Run Test reports the test loss");
    Check(m.predictions.empty() && m.ground_truth.empty() && m.confidences.empty() && m.kept_inputs.empty() &&
              m.row_ids.empty(),
          "no per-row result is kept for a graph that reads several inputs");
    Check(m.rows_note == cyxwiz::kTestRowsNotKept, "the result says the rows are not kept (" + m.rows_note + ")");
    const auto view = cyxwiz::test_report::BuildView(m, nullptr);
    Check(view.note.find(cyxwiz::kTestRowsNotKept) != std::string::npos,
          "Results > Test shows the words (" + view.note + ")");
    std::cout << "  Run Test on named parts: the loss, no rows, and the words\n";
}

void CheckLengthsReachEveryPool() {
    std::cout << "every layer that passes steps passes the lengths, or the pool after it is warned\n";
    const std::vector<std::map<std::string, std::string>> settings = {
        {}, {{"return_sequences", "true"}}, {{"causal", "true"}}, {{"sequence_feature_fusion", "true"}}};
    std::set<int> steps_only, lengths_only, in_section;
    size_t passing = 0, warned = 0;
    for (int k = 0; k < static_cast<int>(gui::NodeType::Unknown); ++k) {
        const auto type = static_cast<gui::NodeType>(k);
        for (const auto& parameters : settings) {
            cyxwiz::CompiledLayer layer;
            layer.type = type;
            layer.parameters = parameters;
            // Tokens -> Embedding -> the layer -> Global Avg Pool, padded rows.
            cyxwiz::TrainingConfiguration config;
            config.token_padding = cyxwiz::TokenPadding{0};
            cyxwiz::CompiledLayer embedding, pool;
            embedding.type = gui::NodeType::Embedding;
            embedding.node_id = 1;
            layer.node_id = 2;
            layer.name = "Layer";
            pool.type = gui::NodeType::GlobalAvgPool;
            pool.node_id = 3;
            config.layers = {embedding, layer, pool};
            // Inside a Conv1D section: Embedding -> Conv1D -> the layer ->
            // the Global Avg Pool closing it.
            cyxwiz::TrainingConfiguration section = config;
            cyxwiz::CompiledLayer conv;
            conv.type = gui::NodeType::Conv1D;
            conv.node_id = 4;
            conv.parameters = {{"filters", "4"}, {"kernel_size", "3"}};
            section.layers = {embedding, conv, layer, pool};
            for (const auto& [model, at] : {std::pair<const cyxwiz::TrainingConfiguration*, size_t>{&config, 1},
                                            std::pair<const cyxwiz::TrainingConfiguration*, size_t>{&section, 2}}) {
                const bool steps = cyxwiz::GivesSequenceSteps(*model, at, true);
                const bool lengths = cyxwiz::KeepsSequenceAxis(*model, at);
                if (steps && !lengths) steps_only.insert(k);
                if (lengths && !steps) lengths_only.insert(k);
            }
            if (cyxwiz::ClosesSequenceConvSection(section, 3)) {
                const bool keeps = cyxwiz::KeepsSequenceAxis(section, 2);
                Check(cyxwiz::LayersReadingSequenceLengths(section).at(3) == keeps,
                      "node type " + std::to_string(k) + " in a Conv1D section: the closing pool reads the lengths "
                      "exactly when it passes them");
                if (keeps && !cyxwiz::KeepsSequenceAxis(config, 1)) in_section.insert(k);
            }
            if (!cyxwiz::PoolsSequenceSteps(config, 2)) continue;
            ++passing;
            const bool reads = cyxwiz::LayersReadingSequenceLengths(config).at(2);
            const auto stop = cyxwiz::SequenceLengthsStop(config, 2);
            if (!reads) ++warned;
            Check(reads ? !stop.has_value() : stop == std::optional<size_t>{1},
                  "node type " + std::to_string(k) + (parameters.empty() ? "" : " (" + parameters.begin()->first + ")") +
                      ": the pool after it reads the lengths, or the warning names it");
        }
    }
    // Cross Attention takes the query's steps; the Length Regulator makes
    // frames and their own lengths (its made lengths), not its input's; a
    // Duration Average gives characters of its input's frames, and an Apply
    // Mask the samples of its sound.
    std::string steps_only_types;
    for (const int type : steps_only) steps_only_types += " " + std::to_string(type);
    Check(steps_only == std::set<int>{static_cast<int>(gui::NodeType::LengthRegulator),
                                      static_cast<int>(gui::NodeType::DurationAverage),
                                      static_cast<int>(gui::NodeType::ApplyMask)},
          "only the Length Regulator, Duration Average and Apply Mask pass steps and stop their input's "
          "lengths (types" +
              steps_only_types + ")");
    Check(lengths_only.empty(), "no layer passes the lengths and ends the steps (" +
                                    std::to_string(lengths_only.size()) + " do)");
    cyxwiz::TrainingConfiguration dense;
    dense.layers.resize(1);
    dense.layers[0].type = gui::NodeType::Dense;
    Check(!cyxwiz::KeepsSequenceAxis(dense, 0),
          "Dense stops the lengths: it reads each row's steps as one row of values");
    Check(in_section == std::set<int>{static_cast<int>(gui::NodeType::BatchNorm)},
          "only Batch Norm passes the steps and the lengths inside a Conv1D section and not outside it (" +
              std::to_string(in_section.size()) + " types do)");
    std::printf("    %zu type settings pass the steps to the pool, %zu of them warned\n", passing, warned);

    // Compiled: a Text Tokenizer's padded table -> Embedding -> Cross
    // Attention (query, key and value the tokens) or Multi-Head Attention ->
    // Global Avg Pool -> Dense. The tokenizer tells the compiler the rows are
    // padded (their lengths come with the batches).
    const auto compiled = [](bool cross, const std::string& category = "text", bool conv = false) {
        Graph g;
        gui::MLNode data;
        data.id = 1;
        data.type = gui::NodeType::DataInput;
        data.name = "Tokens";
        data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
        data.parameters = {{"dataset_name", "pooled_tokens"}, {"file_category", category}};
        gui::MLNode tokenizer = Node(2, gui::NodeType::TextTokenizer, "Tokenizer", 1, 1,
                                     {{"text_col", "text"}, {"max_length", "6"}, {"pad_value", "0"}});
        tokenizer.inputs[0].type = gui::PinType::Dataset;
        tokenizer.outputs[0].type = gui::PinType::Dataset;
        gui::MLNode loss = Node(9, gui::NodeType::MSELoss, "MSE", 0, 0);
        loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
        loss.outputs = {Pin(911, gui::PinType::Loss, "Loss", false)};
        gui::MLNode sgd = Node(10, gui::NodeType::SGD, "SGD", 0, 0);
        sgd.inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
        g.nodes = {data, tokenizer,
                   Node(3, gui::NodeType::Embedding, "Embed", 1, 1, {{"num_embeddings", "20"}, {"embedding_dim", "4"}}),
                   Node(7, gui::NodeType::GlobalAvgPool, "Pool", 1, 1, {{"statistics", "mean"}}),
                   Node(8, gui::NodeType::Dense, "Head", 1, 1, {{"units", "2"}}), loss, sgd};
        if (cross) {
            g.nodes.push_back(Node(5, gui::NodeType::CrossAttention, "Cross", 3, 1, {{"embed_dim", "4"}, {"num_heads", "1"}}));
            g.links = {Link(1, 0, 2, 0), Link(2, 0, 3, 0), Link(3, 0, 5, 0), Link(3, 0, 5, 1), Link(3, 0, 5, 2),
                       Link(5, 0, 7, 0)};
        } else {
            g.nodes.push_back(Node(5, gui::NodeType::MultiHeadAttention, "Attention", 1, 1, {{"embed_dim", "4"}, {"num_heads", "1"}}));
            g.links = {Link(1, 0, 2, 0), Link(2, 0, 3, 0), Link(3, 0, 5, 0), Link(5, 0, 7, 0)};
        }
        if (conv) {
            g.nodes.push_back(Node(6, gui::NodeType::Conv1D, "Conv", 1, 1,
                                   {{"filters", "4"}, {"kernel_size", "3"}, {"stride", "1"}, {"padding", "same"}}));
            g.links.back() = Link(5, 0, 6, 0);
            g.links.push_back(Link(6, 0, 7, 0));
        }
        g.links.push_back(Link(7, 0, 8, 0));
        g.links.push_back(Link(8, 0, 9, 0));
        g.links.push_back(Link(9, 0, 10, 0));
        gui::NodeLink labels;
        labels.id = 991; labels.from_node = 1; labels.from_pin = 112; labels.to_node = 9; labels.to_pin = 902;
        g.links.push_back(labels);
        cyxwiz::GraphCompiler compiler;
        auto config = compiler.Compile(g.nodes, g.links, true);
        if (!config.is_valid) PrintIssues(config);
        return config;
    };
    const auto warning = [](const cyxwiz::TrainingConfiguration& config, const std::string& layer = "Pool") {
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Warning && issue.node_name == layer &&
                issue.message.find("the padding included") != std::string::npos)
                return issue.message;
        return std::string();
    };
    // A text Data Input, as the Engine's loaders tell the compiler.
    cyxwiz::GraphCompilerDatasetHooks text_hooks;
    text_hooks.is_dataset_registered = [](const std::string&) { return false; };
    text_hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "text") return cyxwiz::PreprocessingDomain::Text;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(text_hooks);
    for (const bool cross : {true, false}) {
        const auto config = compiled(cross);
        const std::string name = cross ? "Cross Attention" : "Multi-Head Attention";
        Check(config.is_valid && config.token_padding.has_value(),
              "Tokenizer -> Embedding -> " + name + " -> pool compiles with padded rows");
        if (!config.is_valid) continue;
        size_t pool_index = 0;
        for (size_t i = 0; i < config.layers.size(); ++i)
            if (config.layers[i].name == "Pool") pool_index = i;
        const auto stop = cyxwiz::SequenceLengthsStop(config, pool_index);
        const std::string message = warning(config);
        Check(!stop.has_value() && cyxwiz::LayersReadingSequenceLengths(config).at(pool_index) && message.empty(),
              "after " + name + " the pool reads the lengths, with no warning: " + message);
        if (cross) {
            const auto inputs = cyxwiz::CrossAttentionLengthInputs(config);
            Check(inputs.size() == 1 && inputs[0].refusal.empty() &&
                      cyxwiz::LayersReadingSequenceLengths(config).at(inputs[0].layer),
                  "Cross Attention reads the padded tokens on both Key and Value");
        }
        // A Conv1D between them slides over the padding in the same place.
        const auto convolved = compiled(cross, "text", true);
        const std::string slides = warning(convolved, "Conv");
        Check(convolved.is_valid && slides.empty(), "a Conv1D after " + name + " keeps the Query lengths: " + slides);
    }
    // A table (JSON Lines, CSV, a SQL Query result) whose training path holds
    // the Text Tokenizer is a text graph: the tokenizer decides what the model
    // sees. The compiler used to refuse the tokenizer on a tabular Data Input
    // ("is for text data, but the selected DataInput is tabular"), which kept
    // prompt and response columns from becoming supervised windows in one graph.
    cyxwiz::GraphCompilerDatasetHooks table_hooks;
    table_hooks.is_dataset_registered = [](const std::string&) { return false; };
    table_hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "text") return cyxwiz::PreprocessingDomain::Text;
        if (category == "tabular") return cyxwiz::PreprocessingDomain::Tabular;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(table_hooks);
    {
        const auto config = compiled(false, "tabular");
        bool refused_tokenizer = false;
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error && issue.message.find("is for text data") != std::string::npos)
                refused_tokenizer = true;
        Check(!refused_tokenizer, "a tabular Data Input may feed the Text Tokenizer");
        Check(config.preprocessing_domain == cyxwiz::PreprocessingDomain::Text,
              "a table tokenized on the training path compiles as a text graph");
        Check(config.is_valid && config.token_padding.has_value(),
              "the table's tokenizer rows reach the model as padded token rows");
    }
    // The test's own hooks again (main's).
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
}

int main(int, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_branch_graph_training")) return 1;
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    std::ifstream in(FixturePath(argv[0]));
    Check(in.good(), "branch_graph_pytorch.json is readable");
    const json fixture = json::parse(in);
    for (const auto& c : fixture.at("cases")) {
        try {
            RunCase(c);
        } catch (const std::exception& e) {
            Check(false, c.at("name").get<std::string>() + " threw: " + e.what());
        }
    }
    for (const auto& c : fixture.at("multi_head_cases")) {
        try {
            RunMultiHeadCase(c);
        } catch (const std::exception& e) {
            Check(false, c.at("name").get<std::string>() + " threw: " + e.what());
        }
    }
    try {
        CheckGraphPackageRoundTrip();
    } catch (const std::exception& e) {
        Check(false, std::string("the graph package round trip threw: ") + e.what());
    }
    try {
        CheckGraphFeatureImportance();
    } catch (const std::exception& e) {
        Check(false, std::string("feature importance on the graph model threw: ") + e.what());
    }
    try {
        CheckBranchedGraphReadsLengths();
    } catch (const std::exception& e) {
        Check(false, std::string("padded token rows through branches threw: ") + e.what());
    }
    try {
        CheckBroadcastMergeLengths();
    } catch (const std::exception& e) {
        Check(false, std::string("lengths through a broadcasting merge threw: ") + e.what());
    }
    try {
        CheckLengthsPerPartAtRunTime();
    } catch (const std::exception& e) {
        Check(false, std::string("per-part lengths at run time threw: ") + e.what());
    }
    try {
        CheckRunTestOnNamedParts();
    } catch (const std::exception& e) {
        Check(false, std::string("Run Test on named parts threw: ") + e.what());
    }
    try {
        CheckPooledTokenRows();
        CheckLengthsReachEveryPool();
    } catch (const std::exception& e) {
        Check(false, std::string("global pools over padded token rows threw: ") + e.what());
    }
    try {
        CheckTwoLossTraining();
    } catch (const std::exception& e) {
        Check(false, std::string("the graph training with two losses threw: ") + e.what());
    }
    try {
        CheckTwoLossResume();
    } catch (const std::exception& e) {
        Check(false, std::string("the resume of a graph with two losses threw: ") + e.what());
    }
    try {
        CheckGraphTrainingKeepsBestCheckpoint();
    } catch (const std::exception& e) {
        Check(false, std::string("the graph training with a best checkpoint threw: ") + e.what());
    }

    // The compiler refuses the splits the runtime cannot run, on the node.
    const auto& first = fixture.at("cases").at(0);
    const auto refused = [&](const std::map<std::string, std::string>& params, const std::string& text) {
        auto graph = BuildGraph(first);
        for (auto& node : graph.nodes) {
            if (node.type == gui::NodeType::Split) {
                for (const auto& [key, value] : params) node.parameters[key] = value;
            }
        }
        cyxwiz::GraphCompiler compiler;
        const auto config = compiler.Compile(graph.nodes, graph.links, true);
        bool reported = false;
        for (const auto& issue : config.issues) {
            if (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == "Split" &&
                issue.message.find(text) != std::string::npos) reported = true;
        }
        if (!reported) PrintIssues(config);
        Check(!config.is_valid && reported, "Split refused with '" + text + "'");
    };
    refused({{"dim", "0"}}, "batch");
    refused({{"split_size", "6"}}, "must be less than");
    refused({{"dim", "3"}}, "outside the input");
    {
        auto graph = BuildGraph(first);
        graph.nodes.front().parameters["shape"] = ShapeText({static_cast<size_t>((std::numeric_limits<int>::max)()) + 1});
        cyxwiz::GraphCompiler compiler;
        const auto config = compiler.Compile(graph.nodes, graph.links, true);
        Check(!config.is_valid && config.error_message.find("Split dimension exceeds") != std::string::npos,
              "Split rejects a sample dimension wider than native indices");
    }

    // Add / Multiply / Average broadcast only a size-1 axis on inputs of one
    // rank: rows [5, 3] split 2 | 3 give [3, 3] and [2, 3], refused naming
    // both; a flattened [3] beside [3, 3] is another rank, refused too.
    {
        json c = fixture.at("cases").at(5);
        Check(c.at("name") == "split_broadcast_add", "the broadcast Add case is the sixth");
        c["input"]["shape"] = {4, 5, 3};
        c["split_size"] = 2;
        const auto merge_refused = [](const Graph& graph, const std::string& text, const std::string& what) {
            cyxwiz::GraphCompiler compiler;
            const auto config = compiler.Compile(graph.nodes, graph.links, true);
            bool reported = false;
            for (const auto& issue : config.issues)
                if (issue.level == cyxwiz::IssueLevel::Error && issue.node_name == "Merge" &&
                    issue.message.find(text) != std::string::npos) reported = true;
            if (!reported) PrintIssues(config);
            Check(!config.is_valid && reported, what);
        };
        merge_refused(BuildGraph(c), "Merge needs inputs of one shape: [3, 3] and [2, 3] (inputs of one rank may",
                      "Add of [3, 3] and [2, 3] refused naming both shapes");
        c = fixture.at("cases").at(5);
        auto ranks = BuildGraph(c);
        std::erase_if(ranks.links, [](const gui::NodeLink& link) { return link.to_node == 5 && link.from_pin == 211; });
        ranks.nodes.push_back(Node(8, gui::NodeType::Flatten, "Slice flat", 1, 1));
        ranks.links.push_back(Link(2, 0, 8, 0));
        ranks.links.push_back(Link(8, 0, 5, 1));
        merge_refused(ranks, "Merge needs inputs of one shape: [3, 3] and [3]",
                      "Add of [3, 3] and [3] refused: broadcasting needs one rank");
    }

    // Neither a batch axis nor a malformed integer can be a sample dimension.
    for (const auto* dim : {"-2", "0", "1tail", "2147483648"}) {
        auto graph = BuildGraph(first);
        for (auto& node : graph.nodes) {
            if (node.type == gui::NodeType::Concatenate) node.parameters["dim"] = dim;
        }
        cyxwiz::GraphCompiler compiler;
        const auto config = compiler.Compile(graph.nodes, graph.links, true);
        Check(!config.is_valid && config.error_message.find("Concatenate dim") != std::string::npos,
              std::string("Concatenate refuses invalid dim ") + dim);
    }

    // No allocation: two copies of a sample individually fit size_t, but
    // their joined axis or the full sample product would wrap to zero.
    const size_t half = (std::numeric_limits<size_t>::max)() / 2 + 1;
    const size_t int_half = static_cast<size_t>((std::numeric_limits<int>::max)()) / 2 + 1;
    for (const auto& [shape, error] : std::vector<std::pair<std::vector<size_t>, std::string>>{
             {{half}, "dimension overflow"}, {{1, half}, "sample element count overflow"},
             {{int_half}, "gradient indexing range"}}) {
        auto graph = BuildGraph(first);
        std::erase_if(graph.nodes, [](const auto& node) { return node.id == 2; });
        std::erase_if(graph.links, [](const auto& link) { return link.to_node == 2 || link.from_node == 2; });
        graph.links.push_back(Link(1, 0, 3, 0));
        graph.links.push_back(Link(1, 0, 4, 0));
        for (auto& node : graph.nodes) {
            if (node.id == 1) node.parameters["shape"] = ShapeText(shape);
            if (node.type == gui::NodeType::Dense) node = Node(node.id, gui::NodeType::ReLU, node.name, 1, 1);
        }
        cyxwiz::GraphCompiler compiler;
        const auto config = compiler.Compile(graph.nodes, graph.links, true);
        const bool reported = std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
            return issue.node_name == "Concat" && issue.level == cyxwiz::IssueLevel::Error &&
                   issue.message.find(error) != std::string::npos;
        });
        if (!reported) PrintIssues(config);
        Check(!config.is_valid && reported, std::string("Concatenate rejects ") + error);
    }

    // Dataset Input is retired (Data Input replaced it): a saved graph with one
    // fails to load with a message naming Data Input.
    {
        const json saved = {
            {"nodes", json::array({{{"id", 1}, {"type", static_cast<int>(gui::NodeType::DatasetInput)},
                                    {"name", "Old data"}, {"parameters", json::object()}}})},
            {"links", json::array()}};
        cyxwiz::GraphDocument graph;
        std::string error;
        Check(!cyxwiz::ParseGraphDocument(saved.dump(), graph, error) &&
                  error.find("Data Input node replaced") != std::string::npos,
              "a saved Dataset Input node is refused with a message naming Data Input: " + error);
    }

    // Tensor Reshape is retired (Reshape replaced it): a saved graph with one
    // fails to load with a message naming Reshape.
    {
        const json saved = {
            {"nodes", json::array({{{"id", 1}, {"type", static_cast<int>(gui::NodeType::TensorReshape)},
                                    {"name", "Old reshape"}, {"parameters", json::object()}}})},
            {"links", json::array()}};
        cyxwiz::GraphDocument graph;
        std::string error;
        Check(!cyxwiz::ParseGraphDocument(saved.dump(), graph, error) &&
                  error.find("Reshape node replaced") != std::string::npos,
              "a saved Tensor Reshape node is refused with a message naming Reshape: " + error);
    }

    // Bidirectional and Self Attention are retired (LSTM/GRU/RNN's
    // bidirectional setting and Multi-Head Attention replaced them), as are
    // Shared Encoder and Siamese Branch (metric-learning losses run the model
    // once over the stacked batch): a saved graph with one fails to load with
    // a message naming the replacement.
    for (const auto& [retired, name, replacement] :
         {std::tuple{gui::NodeType::Bidirectional, "Old bidirectional", "bidirectional = true"},
          std::tuple{gui::NodeType::SelfAttention, "Old self attention", "Multi-Head Attention replaced"},
          std::tuple{gui::NodeType::SharedEncoder, "Old shared encoder",
                     "connect the encoder layers straight to the loss"},
          std::tuple{gui::NodeType::SiameseBranch, "Old siamese branch",
                     "connect the encoder layers straight to the loss"},
          // TOFIX140 image transforms: the bundle nodes the single transforms replaced.
          std::tuple{gui::NodeType::Augmentation, "Old augmentation", "Augmentation Preset replaced"},
          std::tuple{gui::NodeType::GeometricTransform, "Old geometric", "Random Crop, Image Rotate"},
          std::tuple{gui::NodeType::ColorTransform, "Old color", "Color Jitter replaced"},
          std::tuple{gui::NodeType::HDF5Dataset, "Old HDF5 reader", "Data Input replaced"},
          std::tuple{gui::NodeType::AudioInput, "Old audio input", "Audio Input node, which Data Input replaced"},
          std::tuple{gui::NodeType::AudioFolderDataset, "Old audio folder", "Audio Folder node, which Data Input replaced"},
          std::tuple{gui::NodeType::HuggingFaceDataset, "Old hub dataset", "Hugging Face Dataset node, which was removed"},
          std::tuple{gui::NodeType::KaggleDataset, "Old Kaggle dataset", "choose Kaggle as its source"},
          std::tuple{gui::NodeType::ImagePreprocessor, "Old preprocessor", "Resize and Normalize replaced"},
          // TOFIX195 S4.3: the RL sketch nodes the native PPO graph replaced.
          std::tuple{gui::NodeType::GymEnvironment, "Old gym", "which Environment replaced"},
          std::tuple{gui::NodeType::ReplayBufferNode, "Old buffer", "which PPO does not use"},
          std::tuple{gui::NodeType::PolicyNetwork, "Old policy", "ending in a Policy Head replaced"},
          std::tuple{gui::NodeType::ValueNetwork, "Old value", "ending in a Value Head replaced"},
          std::tuple{gui::NodeType::RLTraining, "Old RL training", "which PPO replaced"}}) {
        const json saved = {
            {"nodes", json::array({{{"id", 1}, {"type", static_cast<int>(retired)},
                                    {"name", name}, {"parameters", json::object()}}})},
            {"links", json::array()}};
        cyxwiz::GraphDocument graph;
        std::string error;
        Check(!cyxwiz::ParseGraphDocument(saved.dump(), graph, error) &&
                  error.find(replacement) != std::string::npos,
              std::string("a saved ") + name + " node is refused with a message naming its replacement: " + error);
    }

    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    std::cout << "Branched graphs match PyTorch: " << fixture.at("cases").size() << " cases\n";
    return 0;
}
