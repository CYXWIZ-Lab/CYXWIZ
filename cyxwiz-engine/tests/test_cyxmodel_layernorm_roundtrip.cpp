#include "../src/core/formats/cyxmodel_archive.h"
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/model_exporter.h"
#include "computation_truth/test_device_selection.h"
#include "../src/core/executable_model.h"
#include "../src/core/model_importer.h"
#include "../src/core/graph_compiler.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include <nlohmann/json.hpp>
#ifdef CYXWIZ_HAS_ONNX_EXPORT
#include "cross_attention_graph_test_util.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/model_builder.h"
#include <algorithm>
#include <limits>
#include <onnx/onnx_pb.h>
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif
#endif

#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

std::string ReadTreeModelArtifactType(const std::string&, std::string*) {
    return {};
}

} // namespace cyxwiz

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

void CheckNear(float actual,
               float expected,
               float tolerance,
               const std::string& message) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::fabs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << message << ": expected=" << expected
                  << " actual=" << actual << "\n";
        std::exit(1);
    }
}

std::string BuildLayerNormGraphJson() {
    using json = nlohmann::json;
    json graph;
    graph["nodes"] = json::array();
    graph["links"] = json::array();

    graph["nodes"].push_back({
        {"id", 1},
        {"type", static_cast<int>(gui::NodeType::DataInput)},
        {"name", "Input"},
        {"parameters", {
            {"dataset_name", "layernorm_roundtrip_dataset"},
            {"shape", "[4]"}
        }}
    });
    graph["nodes"].push_back({
        {"id", 2},
        {"type", static_cast<int>(gui::NodeType::LayerNorm)},
        {"name", "LayerNorm"},
        {"parameters", {
            {"normalized_shape", "4"},
            {"epsilon", "1e-5"},
            {"elementwise_affine", "true"}
        }}
    });
    graph["nodes"].push_back({
        {"id", 3},
        {"type", static_cast<int>(gui::NodeType::Dense)},
        {"name", "Classifier"},
        {"parameters", {{"units", "2"}}}
    });
    graph["nodes"].push_back({
        {"id", 4},
        {"type", static_cast<int>(gui::NodeType::Output)},
        {"name", "Output"},
        {"parameters", {{"num_classes", "2"}}}
    });
    graph["nodes"].push_back({
        {"id", 5},
        {"type", static_cast<int>(gui::NodeType::MSELoss)},
        {"name", "MSE"},
        {"parameters", json::object()}
    });
    graph["nodes"].push_back({
        {"id", 6},
        {"type", static_cast<int>(gui::NodeType::Adam)},
        {"name", "Adam"},
        {"parameters", {{"learning_rate", "0.001"}}}
    });

    graph["links"].push_back({{"id", 101}, {"from_node", 1}, {"to_node", 2}});
    graph["links"].push_back({{"id", 102}, {"from_node", 2}, {"to_node", 3}});
    graph["links"].push_back({{"id", 103}, {"from_node", 3}, {"to_node", 4}});
    graph["links"].push_back({{"id", 104}, {"from_node", 3}, {"to_node", 5}});
    graph["links"].push_back({{"id", 105}, {"from_node", 6}, {"to_node", 5}});

    return graph.dump();
}

void WriteBinaryProbeFixture(const std::filesystem::path& path) {
    using json = nlohmann::json;
    const json metadata = {
        {"metadata", {
            {"name", "Binary probe fixture"},
            {"author", "CyxWiz"},
            {"description", "CYXW probe regression fixture"}
        }},
        {"modules", json::array({{
            {"name", "Linear(4 -> 2)"},
            {"has_parameters", true},
            {"parameters", json::array({
                {{"name", "weight"}, {"shape", json::array({2, 4})}},
                {{"name", "bias"}, {"shape", json::array({2})}}
            })}
        }})}
    };
    const std::string metadata_text = metadata.dump();
    const uint32_t magic = 0x43595857;
    const uint32_t version = 2;
    const uint64_t metadata_length = metadata_text.size();
    const size_t module_count = 1;

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    output.write(reinterpret_cast<const char*>(&version), sizeof(version));
    output.write(reinterpret_cast<const char*>(&metadata_length),
                 sizeof(metadata_length));
    output.write(metadata_text.data(),
                 static_cast<std::streamsize>(metadata_text.size()));
    output.write(reinterpret_cast<const char*>(&module_count),
                 sizeof(module_count));
}

// Metadata-only probes exercise shapes too large for a real allocation.
// The corresponding full imports below use tiny, correctly sized buffers.
void CheckCountProbes(const std::filesystem::path& root) {
    using nlohmann::json;
    cyxwiz::ModelImporter importer;
    const auto binary = root / "count.cyxmodel";
    const auto safe = root / "count.safetensors";
    const auto write = [](std::ofstream& out, const auto& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    const auto header = [&](const json& shapes, bool legacy) {
        json record = json::object();
        json params = json::array();
        for (size_t i = 0; i < shapes.size(); ++i) {
            const std::string key = "p" + std::to_string(i);
            record[key] = {{"shape", shapes[i]}, {"dtype", "F32"}};
            params.push_back({{"name", key}, {"shape", shapes[i]}});
        }
        std::ofstream out(legacy ? binary : safe, std::ios::binary | std::ios::trunc);
        if (legacy) {
            write(out, uint32_t{0x43595857});
            write(out, uint32_t{2});
            record = {{"modules", json::array({{{"has_parameters", true}, {"parameters", params}}})}};
        }
        const std::string text = record.dump();
        write(out, static_cast<uint64_t>(text.size()));
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (legacy) write(out, size_t{1});
        Check(out.good(), "write probe count fixture");
    };
    for (bool legacy : {true, false}) {
        const auto path = (legacy ? binary : safe).string();
        header(json::parse("[[65536,65536],[],[9223372036854775807,3,0]]"), legacy);
        const auto good = importer.ProbeFile(path);
        Check(good.valid && good.num_parameters == 4294967297ULL,
              "count matrix, scalar and empty axis exactly: " + good.error_message);
        for (const auto* malformed : {"[[-1]]", "[[2.5]]", "[[true]]", "[[0,9223372036854775808]]",
                                      "[[9223372036854775807,3]]", "[[9223372036854775807,2],[2]]"}) {
            header(json::parse(malformed), legacy);
            const auto bad = importer.ProbeFile(path);
            Check(!bad.valid && !bad.error_message.empty(), std::string("expected refusal for ") + malformed);
        }
    }

    // A three-element UInt8 tensor and a two-element Float64 tensor total
    // five elements in 19 bytes. Neither payload is a Float32 tensor.
    const auto payload = [&](int declared, size_t second_bytes) {
        header(json::array({{declared}, {2}}), true);
        std::ofstream out(binary, std::ios::binary | std::ios::app);
        write(out, size_t{2});
        for (size_t i = 0; i < 2; ++i) {
            const std::string name = "p" + std::to_string(i);
            write(out, name.size());
            out << name;
            write(out, size_t{1});
            write(out, i == 0 ? size_t{3} : size_t{2});
            write(out, i == 0 ? cyxwiz::DataType::UInt8 : cyxwiz::DataType::Float64);
            const size_t bytes = i == 0 ? 3 : second_bytes;
            write(out, bytes);
            out << std::string(bytes, '\0');
        }
        out.close();
        cyxwiz::SequentialModel target;
        return importer.ImportCyxModel(binary.string(), target, {});
    };
    const auto loaded = payload(3, 16);
    Check(loaded.success && loaded.num_parameters == 5, "count CYXW elements by dtype: " + loaded.error_message);
    Check(!payload(3, 8).success, "inconsistent Float64 byte size");
    Check(!payload(4, 16).success, "inventory and actual count disagree");
}

void CheckWriterTotals(const std::filesystem::path& root) {
    auto stack = std::make_shared<cyxwiz::SequentialModel>();
    stack->Add<cyxwiz::LinearModule>(4, 2, true);
    cyxwiz::SequentialExecutableModel model(stack);
    cyxwiz::ModelExporter writer;
    cyxwiz::ModelImporter reader;
    const auto file = (root / "linear.safetensors").string();
    const auto saved = writer.ExportSafetensors(model, file, {});
    Check(saved.success && saved.num_parameters == 10 && saved.total_tensor_bytes == 40,
          "Safetensors count and size: " + saved.error_message);
    const auto probe = reader.ProbeFile(file);
    Check(probe.valid && probe.num_parameters == 10, "Safetensors probe: " + probe.error_message);
    cyxwiz::SequentialModel target;
    target.Add<cyxwiz::LinearModule>(4, 2, true);
    const auto loaded = reader.ImportSafetensors(file, target, {});
    Check(loaded.success && loaded.num_parameters == 10, "Safetensors import: " + loaded.error_message);
    if (cyxwiz::ModelExporter::IsFormatSupported(cyxwiz::ModelFormat::ONNX)) {
        const auto onnx = writer.ExportONNX(*stack, (root / "linear.onnx").string(), {});
        Check(onnx.success && onnx.num_parameters == 10 && onnx.total_tensor_bytes == 40,
              "ONNX export totals: " + onnx.error_message);
        std::cout << "ONNX count and byte totals passed\n";
    }
}

#ifdef CYXWIZ_HAS_ONNX_EXPORT
void CheckOnnxParity(const std::filesystem::path& root) {
    using namespace cyxwiz;
    ModelExporter writer;
    const auto path = root / "parity.onnx";
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cyxwiz-parity");
    Ort::SessionOptions cpu;
    cpu.SetIntraOpNumThreads(1);
    cpu.SetInterOpNumThreads(1);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    nlohmann::json observations;
#endif
    constexpr float epsilon = 0.125f;
    const auto exercise = [&](const std::string& name, SequentialModel& model,
                              const std::vector<std::string>& ops, bool probabilities = false) {
        model.SetTraining(false);
        ExportOptions options;
        options.dynamic_axes = {"input:0", "output:0"};
        options.add_softmax_output = probabilities;
        const bool grid = name == "grid";
        if (grid) options.trained_config.emplace().input_shape = {2, 2};
        const auto result = writer.ExportONNX(model, path.string(), options);
        Check(result.success, name + " export: " + result.error_message);
        std::string error;
        const bool valid = writer.ValidateForExport(model, ModelFormat::ONNX, error, options);
        Check(valid, name + " validation: " + error);
        std::ifstream file(path, std::ios::binary);
        onnx::ModelProto proto;
        Check(proto.ParseFromIstream(&file), name + " protobuf");
        file.close();
        const auto& graph = proto.graph();
        Check(graph.input_size() == 1 && graph.output_size() == 1 &&
              graph.input(0).name() == "input" && graph.output(0).name() == "output",
              name + " graph endpoints");
        for (const auto* value : {&graph.input(0), &graph.output(0)}) {
            const auto& type = value->type().tensor_type();
            const auto& shape = type.shape();
            const bool grid_input = grid && value == &graph.input(0);
            Check(type.elem_type() == onnx::TensorProto::FLOAT && shape.dim_size() == (grid_input ? 3 : 2) &&
                  shape.dim(0).dim_param() == "batch_size" && shape.dim(1).dim_value() == 2 &&
                  (!grid_input || shape.dim(2).dim_value() == 2), name + " dynamic Float32 shape");
        }
        Check(graph.node_size() == static_cast<int>(ops.size()), name + " node count");
        for (int i = 0; i < graph.node_size(); ++i) {
            const auto& node = graph.node(i);
            Check(node.op_type() == ops[i], name + " operator " + std::to_string(i));
            if (node.op_type() == "Gemm") {
                const bool has_bias = (name == "dense" || name == "affine") && i == 0;
                Check(node.input_size() == (has_bias ? 3 : 2) &&
                      node.attribute_size() == 1 && node.attribute(0).name() == "transB" &&
                      node.attribute(0).i() == 1, name + " bias and [out,in] weight");
            } else if (node.op_type() == "LayerNormalization") {
                bool axis_ok = false, eps_ok = false;
                for (const auto& attr : node.attribute()) {
                    if (attr.name() == "axis") axis_ok = attr.i() == (grid ? -2 : -1);
                    if (attr.name() == "epsilon") eps_ok = attr.f() == epsilon;
                }
                Check(axis_ok && eps_ok, name + " normalized suffix and explicit epsilon");
                if (name == "no_affine") {
                    Check(node.input_size() == 2 && node.input(1) == graph.node(i - 1).output(0),
                          "use a generated unit scale without adding trainable parameters");
                } else {
                    const std::string layer = grid ? "layer0." : "layer1.";
                    Check(node.input_size() == 3 && node.input(1) == layer + "gamma" && node.input(2) == layer + "beta",
                          name + " affine parameters in scale and bias order");
                }
            } else if (node.op_type() == "Softmax") {
                Check(node.attribute_size() == 1 && node.attribute(0).name() == "axis" &&
                      node.attribute(0).i() == (name == "batch_axis" ? 0 : 1), name + " axis");
            }
        }
        const auto params = model.GetParameters();
        Check(graph.initializer_size() == static_cast<int>(params.size()), name + " initializer count");
        size_t elements = 0;
        for (const auto& init : graph.initializer()) {
            const auto& expected = params.at(init.name());
            elements += expected.NumElements();
            // Native LayerNorm keeps its affine parameters flat. ONNX broadcasts over the full suffix.
            const bool grid_affine = grid && (init.name() == "layer0.gamma" || init.name() == "layer0.beta");
            const auto dims = grid_affine ? std::vector<size_t>{2, 2} : expected.Shape();
            Check(init.data_type() == onnx::TensorProto::FLOAT &&
                  std::vector<size_t>(init.dims().begin(), init.dims().end()) == dims &&
                  init.raw_data().size() == expected.NumBytes() &&
                  std::memcmp(init.raw_data().data(), expected.ReadData(), expected.NumBytes()) == 0,
                  name + " initializer " + init.name());
        }
        Check(result.num_parameters == elements && result.total_tensor_bytes == elements * sizeof(float),
              name + " model parameter totals");
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
        Ort::Session session(env, path.c_str(), cpu);
        float x[] = {-2, 3, 1, -0.5f, 0.25f, -1.5f};
        float grid_x[] = {-2, 3, 1, -0.5f, 0.25f, -1.5f, 2, 1, 4, 4, 4, 4};
        const char* input[] = {"input"};
        const char* output[] = {"output"};
        for (size_t rows : {1u, 3u}) {
            const int64_t shape[] = {static_cast<int64_t>(rows), 2, 2};
            const size_t rank = grid ? 3u : 2u;
            float* values = grid ? grid_x : x;
            auto batch = Ort::Value::CreateTensor<float>(memory, values, rows * (grid ? 4u : 2u), shape, rank);
            auto evaluated = session.Run(Ort::RunOptions{nullptr}, input, &batch, 1, output, 1);
            std::vector<size_t> native_shape{rows, 2};
            if (grid) native_shape.push_back(2);
            const auto native = model.Forward(Tensor(native_shape, values, DataType::Float32));
            const auto info = evaluated.at(0).GetTensorTypeAndShapeInfo();
            Check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  info.GetShape() == std::vector<int64_t>({shape[0], 2}) &&
                  native.Shape() == std::vector<size_t>({rows, 2}), name + " runtime shapes");
            const float* ort = evaluated[0].GetTensorData<float>();
            const float* ref = native.ReadData<float>();
            for (size_t i = 0; i < rows * 2; ++i) {
                Check(std::isfinite(ort[i]) && std::isfinite(ref[i]), name + " finite output");
                CheckNear(ort[i], ref[i], 2e-6f, name + " output " + std::to_string(i));
                if (name == "identity") CheckNear(ort[i], x[i], 1e-6f, "preserve signed input");
            }
            if (rows == 3) {
                observations[name]["native"] = std::vector<float>(ref, ref + rows * 2);
                observations[name]["ort"] = std::vector<float>(ort, ort + rows * 2);
            }
        }
#endif
    };

    const float w1[] = {1, 0.5f, -0.5f, 1, 0.25f, -0.75f};
    const float b1[] = {0.25f, -0.5f, 0.75f};
    const float w2[] = {1, -0.5f, 0.25f, -0.75f, 0.5f, 1};
    SequentialModel dense;
    dense.Add<LinearModule>(2, 3, true);
    dense.Add<TanhModule>();
    dense.Add<LinearModule>(3, 2, false);
    dense.Add<SigmoidModule>();
    dense.SetParameters({{"layer0.weight", Tensor({3, 2}, w1, DataType::Float32)},
                         {"layer0.bias", Tensor({3}, b1, DataType::Float32)},
                         {"layer2.weight", Tensor({2, 3}, w2, DataType::Float32)}});
    exercise("dense", dense, {"Gemm", "Tanh", "Gemm", "Sigmoid"});

    const float eye[] = {1, 0, 0, 1};
    const Tensor identity({2, 2}, eye, DataType::Float32);
    SequentialModel linear;
    linear.Add<LinearModule>(2, 2, false);
    linear.Add<LinearModule>(2, 2, false);
    linear.SetParameters({{"layer0.weight", identity}, {"layer1.weight", identity}});
    exercise("identity", linear, {"Gemm", "Gemm"});
    linear.Add<SoftmaxModule>(-1);
    exercise("softmax", linear, {"Gemm", "Gemm", "Softmax"}, true);
    // Flatten(1) on rows leaves a feature Softmax intact. The probability option must not apply it twice.
    linear.Add<FlattenModule>(1);
    exercise("flat_softmax", linear, {"Gemm", "Gemm", "Softmax", "Flatten"}, true);

    const float gamma[] = {0.5f, 1.5f, -0.25f, 2.0f};
    const float beta[] = {0.125f, -0.25f, 0.375f, -0.5f};
    SequentialModel affine;
    affine.Add<LinearModule>(2, 3, true);
    affine.Add<LayerNormModule>(std::vector<int>{3}, epsilon, true);
    affine.Add<LinearModule>(3, 2, false);
    affine.SetParameters({{"layer0.weight", Tensor({3, 2}, w1, DataType::Float32)},
                          {"layer0.bias", Tensor({3}, b1, DataType::Float32)},
                          {"layer1.gamma", Tensor({3}, gamma, DataType::Float32)},
                          {"layer1.beta", Tensor({3}, beta, DataType::Float32)},
                          {"layer2.weight", Tensor({2, 3}, w2, DataType::Float32)}});
    exercise("affine", affine, {"Gemm", "LayerNormalization", "Gemm"});

    SequentialModel no_affine;
    no_affine.Add<LayerNormModule>(std::vector<int>{2}, epsilon, false);
    no_affine.Add<LinearModule>(2, 2, false);
    no_affine.SetParameters({{"layer1.weight", identity}});
    exercise("no_affine", no_affine, {"Constant", "ConstantOfShape", "LayerNormalization", "Gemm"});

    const float projection[] = {1, -0.5f, 0.25f, 0, -0.75f, 0.5f, 1, 0.25f};
    SequentialModel grid;
    grid.Add<LayerNormModule>(std::vector<int>{2, 2}, epsilon, true);
    grid.Add<FlattenModule>(1);
    grid.Add<LinearModule>(4, 2, false);
    grid.SetParameters({{"layer0.gamma", Tensor({4}, gamma, DataType::Float32)},
                        {"layer0.beta", Tensor({4}, beta, DataType::Float32)},
                        {"layer2.weight", Tensor({2, 4}, projection, DataType::Float32)}});
    exercise("grid", grid, {"LayerNormalization", "Flatten", "Gemm"});

    SequentialModel axis;
    axis.Add<LinearModule>(2, 2, false);
    axis.Add<SoftmaxModule>(0);
    axis.SetParameters({{"layer0.weight", identity}});
    exercise("batch_axis", axis, {"Gemm", "Softmax"});

    // Older opsets require a bias and flatten non-final Softmax axes.
    ExportOptions old_opset;
    old_opset.onnx_opset_version = 10;
    const auto bias = writer.ExportONNX(linear, path.string(), old_opset);
    Check(!bias.success && bias.error_message.find("without bias") != std::string::npos,
          "refuse bias-free Gemm before opset 11");
    old_opset.onnx_opset_version = 12;
    const auto axis_result = writer.ExportONNX(axis, path.string(), old_opset);
    Check(!axis_result.success && axis_result.error_message.find("non-final axis") != std::string::npos,
          "preserve Softmax semantics on older opsets");
    old_opset.onnx_opset_version = 16;
    const auto norm = writer.ExportONNX(affine, path.string(), old_opset);
    Check(!norm.success && norm.error_message.find("LayerNorm") != std::string::npos &&
          norm.error_message.find("opset 17") != std::string::npos, "LayerNormalization needs opset 17");

    // A failed export must leave the previous valid model untouched.
    const auto rejected = [&](SequentialModel& model, const std::string& reason) {
        std::string error;
        Check(!writer.ValidateForExport(model, ModelFormat::ONNX, error) &&
              error.find(reason) != std::string::npos, "validate " + reason + ": " + error);
        const auto r = writer.ExportONNX(model, path.string(), {});
        std::ifstream file(path, std::ios::binary);
        onnx::ModelProto previous;
        Check(!r.success && r.error_message.find(reason) != std::string::npos &&
              previous.ParseFromIstream(&file) && previous.graph().node_size() == 2 &&
              previous.graph().node(1).op_type() == "Softmax", "reject " + reason + ": " + r.error_message);
    };
    linear.Add<LayerNormModule>(std::vector<int>{3}, epsilon, true);
    rejected(linear, "LayerNorm");
    affine.SetParameters({{"layer1.gamma", Tensor::Ones({2})}});
    rejected(affine, "LayerNorm");
    no_affine.Add<BatchNormModule>(2);
    rejected(no_affine, "BatchNorm");
    axis.SetParameters({{"layer0.weight", Tensor({2, 2}, DataType::Float64)}});
    rejected(axis, "Float32");
    dense.Add<LinearModule>(3, 1, false);
    rejected(dense, "in_features");
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    std::cout << "ONNX_PARITY " << observations.dump() << '\n';
#endif
    std::cout << "ONNX operator, shape, weight and rejection checks passed\n";
}

void CheckLengthsInput(const onnx::GraphProto& graph, const std::string& name) {
    const auto input = std::find_if(graph.input().begin(), graph.input().end(),
                                    [&](const auto& v) { return v.name() == name; });
    Check(input != graph.input().end(), "missing ONNX input " + name);
    const auto& type = input->type().tensor_type();
    Check(type.elem_type() == onnx::TensorProto::INT64 && type.shape().dim_size() == 1 &&
          type.shape().dim(0).dim_param() == "batch_size", name + " must be Int64 [B]");
}

#ifdef CYXWIZ_TEST_ONNX_RUNTIME
// ONNX symbolic batch dimensions alone do not prevent singleton broadcasts.
void CheckInvalidLengths(Ort::Session& session, const std::vector<const char*>& names,
                         std::vector<Ort::Value>& inputs, const std::string& why) {
    const char* output[] = {"output"};
    try {
        Ort::RunOptions expected_failure;
        expected_failure.SetRunLogSeverityLevel(ORT_LOGGING_LEVEL_FATAL);
        (void)session.Run(expected_failure, names.data(), inputs.data(), inputs.size(), output, 1);
    } catch (const Ort::Exception&) {
        return;
    }
    Check(false, "ONNX accepted " + why);
}
#endif

// Compile the pin-reversed split graphs from the PyTorch training test.
// Replace the two splits with three independently named feeds for both
// padded and unpadded cross-attention.
void CheckOnnxAttention(const std::filesystem::path& root) {
    using namespace cyxwiz;
    using nlohmann::json;
    std::ifstream input(std::filesystem::path(__FILE__).parent_path() /
                        "computation_truth/fixtures/cross_attention_graph_pytorch.json");
    Check(input.good(), "read PyTorch cross-attention fixture");
    const auto fixture = json::parse(input);
    ModelExporter writer;
    const auto path = root / "attention.onnx";
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cyxwiz-attention");
    Ort::SessionOptions cpu;
    cpu.SetIntraOpNumThreads(1);
    cpu.SetInterOpNumThreads(1);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    json observations, masked;
#endif
    for (const std::string name : {"kv_shared", "kv_separate", "fields", "padded_fields"}) {
        const bool padded = name == "padded_fields";
        const bool fields = name == "fields" || padded;
        const bool separate = name != "kv_shared";
        const auto& c = fixture.at("cases").at(separate ? 1 : 0);
        const size_t steps = separate ? 8 : 6;
        const auto& x = c.at("input");
        const auto values = x.at("values").get<std::vector<float>>();
        const auto reference = c.at("output").at("values").get<std::vector<float>>();
        Check(c.at("name") == (separate ? "kv_separate" : "kv_shared") &&
              x.at("shape") == json::array({3, steps, 4}) && values.size() == 3 * steps * 4 &&
              c.at("output").at("shape") == json::array({3, 3}) && reference.size() == 9,
              name + " PyTorch fixture dimensions");
        const auto graph = test::cross_attention_graph::CrossAttentionGraph(
            {steps, 4}, c.at("splits").get<std::vector<int>>(), 4, 2, 3, separate);
        auto config = GraphCompiler().Compile(graph.nodes, graph.links, true);
        Check(config.is_valid, name + " compile");
        auto& plan = config.graph_plan;
        if (fields) {
            config.graph_op_node_ids.clear();
            std::erase_if(plan.nodes, [](const auto& n) { return n.type == ::gui::NodeType::Split; });
            std::erase_if(plan.edges, [](const auto& e) { return e.to_node_id == 2 || e.to_node_id == 3; });
            config.field_node_id = plan.field_node_id = plan.data_node_id;
            config.fields = plan.field_pins = {
                // The head flattens all query rows. Only K and V have length readers.
                {"query", 121, FieldRole::Input, padded, DataType::Float32, -1, {2, 4}},
                {"key",   122, FieldRole::Input, padded, DataType::Float32, -1, {3, 4}},
                {"value", 123, FieldRole::Input, padded, DataType::Float32, -1, {3, 4}}};
            for (auto& node : plan.nodes) {
                if (node.node_id == plan.data_node_id) node.output_pin_ids = {121, 122, 123, plan.label_pin_id};
            }
            plan.data_pin_id = -1;
            for (auto& e : plan.edges) {
                if (e.to_node_id != 5) continue;
                e.from_node_id = plan.data_node_id;
                e.from_pin_id = plan.field_pins.at(static_cast<size_t>(e.to_pin_id - 501)).pin_id;
            }
        }
        auto built = BuildExecutableFromConfig(config);
        Check(built.ok(), name + " build: " + built.error_message);
        auto& model = *built.model;
        Check(model.ReadsSequenceLengths() == padded, name + " native length routing");
        auto params = model.GetParameters();
        for (auto& [key, param] : params) {
            const auto suffix = key.substr(key.find('.') + 1);
            const auto& source = (suffix == "weight" || suffix == "bias") ? c.at("head") : c.at("attention");
            const auto& entry = source.at(suffix);
            const auto weights = entry.at("values").get<std::vector<float>>();
            Check(entry.at("shape") == json(param.Shape()) && weights.size() == param.NumElements(),
                  name + " parameter shape " + key);
            param = Tensor(param.Shape(), weights.data(), DataType::Float32);
        }
        model.SetParameters(params);
        model.SetTraining(false);
        ExportOptions options;
        options.format = ModelFormat::ONNX;
        options.onnx_opset_version = fields ? 20 : separate ? 17 : 13;
        // A named run can retain the original flat source shape in its training metadata.
        if (separate) options.trained_config.emplace().input_shape = {8, 4};
        Check(ModelExporter::IsAttentionGraph(model), name + " attention export selection");
        if (!separate) {
            // Dataset v2 keeps the wired output pin but has no dedicated Data pin.
            auto dataset = config;
            dataset.graph_plan.data_pin_id = -1;
            auto rebuilt = BuildExecutableFromConfig(dataset);
            Check(rebuilt.ok(), "Dataset v2 build: " + rebuilt.error_message);
            std::string error;
            const bool valid = writer.ValidateForExport(*rebuilt.model, ModelFormat::ONNX, error, options);
            Check(valid, "Dataset v2 attention validation: " + error);

            // Softmax over [B,1,E] already normalizes every flattened row.
            // Two query steps hold two distributions and need the requested
            // final Softmax. The attention score has its own Softmax in both.
            for (int queries : {1, 2}) {
                auto prob = graph;
                for (auto& n : prob.nodes) {
                    if (n.id == 2) n.parameters["split_size"] = std::to_string(queries);
                    if (n.id == 5) n.parameters["use_bias"] = "false";
                    if (n.id == 6) {
                        n.type = ::gui::NodeType::Softmax;
                        n.parameters = {{"dim", "-1"}};
                    }
                    if (n.id == 7) {
                        n.type = ::gui::NodeType::Flatten;
                        n.parameters.clear();
                    }
                }
                const auto pc = GraphCompiler().Compile(prob.nodes, prob.links, true);
                Check(pc.is_valid, "probability graph: " + pc.error_message);
                auto built_prob = BuildExecutableFromConfig(pc);
                Check(built_prob.ok(), "probability model: " + built_prob.error_message);
                auto opts = options;
                opts.add_softmax_output = true;
                const auto saved_prob = writer.Export(*built_prob.model, nullptr, nullptr, "", path.string(), opts);
                Check(saved_prob.success && saved_prob.num_parameters == 64,
                      "four bias-free projections: " + saved_prob.error_message);
                std::ifstream stream(path, std::ios::binary);
                onnx::ModelProto check;
                Check(check.ParseFromIstream(&stream), "bias-free attention protobuf");
                const auto& nodes = check.graph().node();
                Check(std::count_if(nodes.begin(), nodes.end(), [](const auto& n) {
                          return n.op_type() == "Softmax";
                      }) == queries + 1, "one probability distribution per flattened row");
            }
        }
        const auto result = writer.Export(model, nullptr, nullptr, "", path.string(), options);
        Check(result.success, name + " ONNX export: " + result.error_message);
        std::string validation;
        const bool accepted = writer.ValidateForExport(model, ModelFormat::ONNX, validation, options);
        Check(accepted, name + " ONNX validation: " + validation);
        // Four projections 4 -> 4 and a classifier 8 -> 3, all with biases.
        Check(result.num_parameters == 107 && result.total_tensor_bytes == 107 * sizeof(float),
              name + " learned parameters exclude generated shape and scaling constants");
        std::ifstream saved(path, std::ios::binary);
        onnx::ModelProto proto;
        Check(proto.ParseFromIstream(&saved), name + " ONNX protobuf");
        saved.close();
        const auto& g = proto.graph();
        Check(proto.opset_import_size() == 1 && proto.opset_import(0).version() == options.onnx_opset_version &&
              g.input_size() == (padded ? 5 : fields ? 3 : 1) && g.output_size() == 1 && g.output(0).name() == "output",
              name + " opset and inference endpoints");
        if (padded) {
            CheckLengthsInput(g, "key_lengths");
            CheckLengthsInput(g, "value_lengths");
        }
        const auto& out = g.output(0).type().tensor_type();
        Check(out.elem_type() == onnx::TensorProto::FLOAT && out.shape().dim_size() == 2 &&
              out.shape().dim(0).dim_param() == "batch_size" && out.shape().dim(1).dim_value() == 3,
              name + " dynamic Float32 predictions");
        // Per-row offsets and counts in the PyTorch fixture, deliberately in
        // a different order from the compiled pins and the graph's links.
        struct Feed { const char* name; size_t first; size_t count; };
        std::vector<Feed> feeds{{"input", 0, steps}};
        if (fields) feeds = {{"key", 2, 3}, {"query", 0, 2}, {"value", 5, 3}};
        for (const auto& feed : feeds) {
            const auto pin = std::find_if(g.input().begin(), g.input().end(),
                                          [&](const auto& v) { return v.name() == feed.name; });
            Check(pin != g.input().end(), name + " input " + feed.name);
            const auto& type = pin->type().tensor_type();
            Check(type.elem_type() == onnx::TensorProto::FLOAT && type.shape().dim_size() == 3 &&
                  type.shape().dim(0).dim_param() == "batch_size" &&
                  type.shape().dim(1).dim_value() == static_cast<int64_t>(feed.count) &&
                  type.shape().dim(2).dim_value() == 4, name + " shape " + feed.name);
        }
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
        Ort::Session session(env, path.c_str(), cpu);
        const char* output[] = {"output"};
        for (size_t rows : {1u, 3u}) {
            Batch batch;
            batch.size = rows;
            std::vector<const char*> names;
            std::vector<std::vector<float>> buffers;
            std::vector<Ort::Value> inputs;
            buffers.reserve(feeds.size());
            for (const auto& feed : feeds) {
                names.push_back(feed.name);
                auto& data = buffers.emplace_back(rows * feed.count * 4);
                for (size_t row = 0; row < rows; ++row) {
                    std::copy_n(values.data() + (row * steps + feed.first) * 4,
                                feed.count * 4, data.data() + row * feed.count * 4);
                }
                const int64_t dims[] = {static_cast<int64_t>(rows), static_cast<int64_t>(feed.count), 4};
                inputs.push_back(Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), dims, 3));
                if (fields) batch.fields.push_back({feed.name, Tensor({rows, feed.count, 4}, data.data()), Tensor()});
            }
            int64_t key_lengths[] = {2, 1, 3}, value_lengths[] = {2, 1, 3};
            const int64_t length_shape[] = {static_cast<int64_t>(rows)};
            const auto bind_lengths = [&] {
                const int32_t valid[] = {2, 1, 3};
                for (size_t f : {1u, 2u}) {
                    model.SetSequenceLengths(f, std::make_shared<SequenceLengths>(
                        Tensor({rows}, valid, DataType::Int32), 3));
                }
            };
            if (padded) {
                bind_lengths();
                names.insert(names.end(), {"value_lengths", "key_lengths"});
                for (int64_t* data : {value_lengths, key_lengths})
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, data, rows, length_shape, 1));
            }
            const auto native = fields ? model.ForwardFields(batch)
                                       : model.Forward(Tensor({rows, steps, 4}, values.data()));
            auto evaluated = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), output, 1);
            const auto info = evaluated.at(0).GetTensorTypeAndShapeInfo();
            Check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  info.GetShape() == std::vector<int64_t>({static_cast<int64_t>(rows), 3}) &&
                  native.Shape() == std::vector<size_t>({rows, 3}), name + " runtime shapes");
            const float* ref = native.ReadData<float>();
            const float* ort = evaluated[0].GetTensorData<float>();
            for (size_t i = 0; i < rows * 3; ++i) {
                if (!padded) {
                    CheckNear(ref[i], reference[i], 2e-6f, name + " native vs PyTorch");
                    CheckNear(ort[i], reference[i], 2e-6f, name + " ONNX vs PyTorch");
                }
                CheckNear(ort[i], ref[i], 2e-6f, name + " ONNX vs native");
            }
            (padded ? masked : observations)["cases"].push_back({{"name", name}, {"batch", rows},
                {"native", std::vector<float>(ref, ref + rows * 3)}, {"onnx", std::vector<float>(ort, ort + rows * 3)}});
            if (padded) {
                // Perturb only the excluded keys and values, keeping all query positions.
                for (size_t i : {0u, 2u}) {
                    auto& data = buffers[i];
                    for (size_t r = 0; r < rows; ++r) {
                        for (size_t t = static_cast<size_t>(key_lengths[r]); t < 3; ++t)
                            std::fill_n(data.data() + (r * 3 + t) * 4, 4, i == 0 ? -13.f : 17.f);
                    }
                    batch.fields[i].values = Tensor({rows, 3, 4}, data.data());
                }
                bind_lengths();
                const auto changed = model.ForwardFields(batch);
                auto again = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), output, 1);
                const auto* altered = changed.ReadData<float>();
                const auto* changed_ort = again[0].GetTensorData<float>();
                for (size_t i = 0; i < rows * 3; ++i) {
                    CheckNear(altered[i], ref[i], 2e-6f, name + " native ignores padding");
                    CheckNear(changed_ort[i], ort[i], 2e-6f, name + " ONNX ignores padding");
                }
                if (rows == 3) {
                    value_lengths[1] = 2;
                    CheckInvalidLengths(session, names, inputs, "unequal K and V lengths at row 1");
                    key_lengths[1] = value_lengths[1] = 4;
                    CheckInvalidLengths(session, names, inputs, "length beyond last key");
                    key_lengths[1] = value_lengths[1] = 1;
                    const int64_t one[] = {1};
                    inputs.back() = Ort::Value::CreateTensor<int64_t>(memory, key_lengths, 1, one, 1);
                    CheckInvalidLengths(session, names, inputs, "singleton key lengths");
                }
            } else if (fields && rows == 3) {
                // A symbolic axis name alone doesn't stop MatMul from
                // broadcasting one sample's context to the whole batch.
                const int64_t single[] = {1, 3, 4};
                for (size_t i : {0u, 2u}) {
                    inputs[i] = Ort::Value::CreateTensor<float>(memory, buffers[i].data(), 12, single, 3);
                }
                bool refused = false;
                try {
                    (void)session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), output, 1);
                } catch (const Ort::Exception&) {
                    refused = true;
                }
                Check(refused, name + " reject singleton context broadcast across different samples");
            }
        }
#endif
        // Validation and serialization must agree and leave the preceding file untouched.
        const auto reject = [&](IExecutableModel& bad, const ExportOptions& opts, const std::string& why) {
            std::string error;
            const bool valid = writer.ValidateForExport(bad, ModelFormat::ONNX, error, opts);
            Check(!valid && !error.empty(), name + " validate rejection of " + why);
            const auto attempt = writer.Export(bad, nullptr, nullptr, "", path.string(), opts);
            std::ifstream previous(path, std::ios::binary);
            onnx::ModelProto after;
            Check(!attempt.success && !attempt.error_message.empty() && after.ParseFromIstream(&previous) &&
                  after.SerializeAsString() == proto.SerializeAsString(), name + " reject " + why);
        };
        const auto bad_plan = [&](const std::string& why, auto change) {
            auto bad = config;
            change(bad.graph_plan);
            bad.fields = bad.graph_plan.field_pins;
            auto other = BuildExecutableFromConfig(bad);
            Check(other.ok(), name + " construct " + why + ": " + other.error_message);
            reject(*other.model, options, why);
        };
        if (padded) {
            bad_plan("input collides with length name", [](auto& p) { p.field_pins[0].name = "key_lengths"; });
            bad_plan("padded context exceeds native Int32 lengths", [](auto& p) {
                const size_t too_long = static_cast<size_t>((std::numeric_limits<int32_t>::max)()) + 1;
                p.field_pins[1].sample_shape[0] = p.field_pins[2].sample_shape[0] = too_long;
            });
            model.RouteSequenceLengths({{0, 1, CrossAttentionModule::kKeyLengthsSlot}});
            reject(model, options, "missing Value length route");
        } else if (!separate) {
            auto old = options;
            old.onnx_opset_version = 12;
            reject(model, old, "old opset");
            bad_plan("missing Value and duplicated Key", [](auto& p) {
                for (auto& e : p.edges)
                    if (e.to_node_id == 5 && e.to_pin_id == 503) e.to_pin_id = 502;
            });
            bad_plan("rows interpreted as steps", [](auto& p) {
                for (auto& e : p.edges)
                    if (e.to_node_id == 2) e.rows_as_steps = {6, 4};
            });
        } else if (fields) {
            bad_plan("unequal key and value lengths", [](auto& p) { p.field_pins[2].sample_shape[0] = 4; });
            bad_plan("duplicate input name", [](auto& p) { p.field_pins[0].name = "key"; });
            bad_plan("input name collides with weights", [](auto& p) { p.field_pins[0].name = "layer0.W_q"; });
            bad_plan("integer query", [](auto& p) { p.field_pins[0].dtype = DataType::Int32; });
            auto unknown = options;
            unknown.dynamic_axes = {"query:1"};
            reject(model, unknown, "dynamic sequence axis");
            unknown.dynamic_axes = {"input:0"};
            reject(model, unknown, "nonexistent named input");
            bad_plan("oversized key axis", [](auto& p) {
                p.field_pins[1].sample_shape[0] = p.field_pins[2].sample_shape[0] = (std::numeric_limits<size_t>::max)();
            });
            bad_plan("representable axes with overflowing product", [](auto& p) {
                // The key width is four. No tensor of this shape should be allocated.
                const size_t too_long = (std::numeric_limits<size_t>::max)() / 4 + 1;
                p.field_pins[1].sample_shape[0] = p.field_pins[2].sample_shape[0] = too_long;
            });
        } else {
            auto wrong = options;
            wrong.trained_config->input_shape = {4, 8};
            reject(model, wrong, "transposed saved shape");
        }
    }
    // Reuse the three asymmetric rows as self-attention sequences, including
    // the padded queries. Keep one or two distinct KV groups for MQA / GQA.
    const auto& c = fixture.at("cases").at(1);
    struct SelfCase {
        std::string name;
        int heads;
        int kv_heads;
        bool causal;
        int window;
        bool lengths;
    };
    const SelfCase cases[] = {
        {"self_padded",   2, 0, false, 0, true},
        {"causal",        2, 0, true,  0, false},
        {"causal_padded", 2, 0, true,  0, true},
        {"window",        2, 0, true,  2, false},
        {"causal_gqa",    4, 2, true,  0, false},
        {"padded_gqa",    4, 2, false, 0, true},
        {"window_mqa",    2, 1, true,  2, false},
        {"causal_then_padded", 2, 0, true, 0, true},
    };
    for (const auto& tc : cases) {
        MultiHeadAttentionOptions opts;
        opts.causal = tc.causal;
        opts.sliding_window = tc.window;
        opts.num_kv_heads = tc.kv_heads;
        auto stack = std::make_shared<SequentialModel>();
        stack->Add<MultiHeadAttentionModule>(4, tc.heads, 0.f, true, opts);
        // The compiler routes lengths past causal attention to the next
        // bidirectional layer. Real queries cannot attend to future padding.
        const bool two_layers = tc.name == "causal_then_padded";
        if (two_layers) stack->Add<MultiHeadAttentionModule>(4, tc.heads);
        SequentialExecutableModel model(stack);
        if (tc.lengths) model.RouteSequenceLengths({{two_layers ? 1u : 0u, 0}});
        auto params = model.GetParameters();
        for (auto& [key, param] : params) {
            const auto suffix = key.substr(key.find('.') + 1);
            const auto data = c.at("attention").at(suffix).at("values").get<std::vector<float>>();
            const bool kv = suffix.ends_with("_k") || suffix.ends_with("_v");
            Check(param.NumElements() * (kv && tc.kv_heads ? 2 : 1) == data.size(),
                  tc.name + " projection shape " + key);
            param = Tensor(param.Shape(), data.data(), DataType::Float32);
        }
        model.SetParameters(params);
        model.SetTraining(false);
        ExportOptions options;
        options.format = ModelFormat::ONNX;
        options.onnx_opset_version = tc.lengths ? 13 : 20;
        options.trained_config.emplace().input_shape = {8, 4};
        std::string error;
        const bool valid = writer.ValidateForExport(model, ModelFormat::ONNX, error, options);
        Check(valid, tc.name + " validation: " + error);
        const auto result = writer.Export(model, nullptr, nullptr, "", path.string(), options);
        const size_t count = (tc.kv_heads ? 60 : 80) * stack->Size();
        Check(result.success && result.num_parameters == count && result.total_tensor_bytes == count * sizeof(float),
              tc.name + " export: " + result.error_message);
        std::ifstream saved(path, std::ios::binary);
        onnx::ModelProto proto;
        Check(proto.ParseFromIstream(&saved), tc.name + " protobuf");
        saved.close();
        const auto& g = proto.graph();
        Check(g.input_size() == (tc.lengths ? 2 : 1) && g.output_size() == 1, tc.name + " endpoints");
        if (tc.lengths) CheckLengthsInput(g, "lengths");
        const auto& out = g.output(0).type().tensor_type();
        Check(out.elem_type() == onnx::TensorProto::FLOAT && out.shape().dim_size() == 3 &&
              out.shape().dim(0).dim_param() == "batch_size" && out.shape().dim(1).dim_value() == 8 &&
              out.shape().dim(2).dim_value() == 4, tc.name + " dynamic Float32 [B,T,E]");
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
        Ort::Session session(env, path.c_str(), cpu);
        auto data = c.at("input").at("values").get<std::vector<float>>();
        const char* output[] = {"output"};
        for (size_t rows : {1u, 3u}) {
            const int64_t dims[] = {static_cast<int64_t>(rows), 8, 4};
            std::vector<const char*> names{"input"};
            std::vector<Ort::Value> inputs;
            inputs.push_back(Ort::Value::CreateTensor<float>(memory, data.data(), rows * 32, dims, 3));
            int64_t lengths[] = {3, 1, 8};
            if (tc.lengths) {
                names.push_back("lengths");
                inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, lengths, rows, dims, 1));
                const int32_t valid_steps[] = {3, 1, 8};
                model.SetSequenceLengths(0, std::make_shared<SequenceLengths>(
                    Tensor({rows}, valid_steps, DataType::Int32), 8));
            }
            const auto native = model.Forward(Tensor({rows, 8, 4}, data.data()));
            auto evaluated = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), output, 1);
            const auto info = evaluated.at(0).GetTensorTypeAndShapeInfo();
            Check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  info.GetShape() == std::vector<int64_t>({dims[0], 8, 4}) &&
                  native.Shape() == std::vector<size_t>({rows, 8, 4}), tc.name + " runtime output");
            const float* ref = native.ReadData<float>();
            const float* ort = evaluated[0].GetTensorData<float>();
            for (size_t i = 0; i < rows * 32; ++i) CheckNear(ort[i], ref[i], 2e-6f, tc.name + " ONNX vs native");
            masked["cases"].push_back({{"name", tc.name}, {"batch", rows},
                {"native", std::vector<float>(ref, ref + rows * 32)}, {"onnx", std::vector<float>(ort, ort + rows * 32)}});
            if (tc.lengths && rows == 3) {
                lengths[2] = 0;
                CheckInvalidLengths(session, names, inputs, "empty sequence");
                lengths[2] = (int64_t{1} << 32) + 2;
                CheckInvalidLengths(session, names, inputs, "oversized length that narrows to two");
                lengths[2] = 8;
                const int64_t one[] = {1};
                inputs.back() = Ort::Value::CreateTensor<int64_t>(memory, lengths, 1, one, 1);
                CheckInvalidLengths(session, names, inputs, "singleton self-attention lengths");
            }
        }
#endif
        auto wrong = options;
        wrong.trained_config->input_shape = {4, 8};
        Check(!writer.ValidateForExport(model, ModelFormat::ONNX, error, wrong) && !error.empty(),
              tc.name + " refuse transposed input shape");
        wrong = options;
        wrong.onnx_opset_version = 12;
        Check(!writer.ValidateForExport(model, ModelFormat::ONNX, error, wrong) && !error.empty(),
              tc.name + " refuse unsupported opset");
        wrong = options;
        wrong.sequence_length_readers = {true};
        Check(!writer.ValidateForExport(*model.AsSequentialModel(), ModelFormat::ONNX, error, wrong) &&
                  !error.empty(), tc.name + " refuse an unrouted length flag");
        wrong.sequence_length_readers.clear();
        wrong.token_pad_id = 0;
        Check(!writer.ValidateForExport(model, ModelFormat::ONNX, error, wrong) && !error.empty(),
              tc.name + " refuse token padding on projected Float32 input");
    }
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    std::cout << "ONNX cross-attention observations " << observations.dump() << '\n';
    // Flush before the subsequent model importer logs to the same redirected stream.
    std::cout << "ONNX masked attention observations " << masked.dump() << std::endl;
#endif
    std::cout << "ONNX cross-attention and self-attention checks passed\n";
}
#endif

void CheckLegacyDenseStack(const std::filesystem::path& root) {
    // Layer 10 sorts before 2 as text. Both layers have the same shapes
    // and byte-identical biases, but different weights.
    cyxwiz::formats::CyxModelAssets weights;
    std::map<std::string, std::vector<int64_t>> shapes;
    for (int layer : {2, 10}) {
        const auto prefix = "layer" + std::to_string(layer);
        const float value = static_cast<float>(layer);
        const float matrix[] = {value, 0, 0, value};
        auto& bytes = weights[prefix + ".weight"];
        bytes.resize(sizeof(matrix));
        std::memcpy(bytes.data(), matrix, sizeof(matrix));
        shapes[prefix + ".weight"] = {2, 2};
        weights[prefix + ".bias"].resize(2 * sizeof(float), 0);
        shapes[prefix + ".bias"] = {2};
    }

    const auto binary = root / "dense.cyxmodel";
    const auto folder = root / "legacy";
    cyxwiz::formats::CyxModelFormat format;
    cyxwiz::ModelManifest manifest;
    manifest.has_graph = false;
    cyxwiz::ExportOptions options;
    options.include_graph = false;
    Check(format.Create(binary.string(), manifest, "", {}, nullptr, weights, shapes, nullptr, options),
          "create Dense fixture " + format.GetLastError());
    using cyxwiz::formats::CyxModelArchive;
    CyxModelArchive::WriteDirectory(folder, CyxModelArchive::Read(binary));

    cyxwiz::ModelImporter importer;
    cyxwiz::ImportOptions strict;
    strict.strict_mode = true;
    cyxwiz::SequentialModel current;
    Check(!importer.ImportCyxModel(binary.string(), current, strict).success && current.Size() == 0,
          "a v3 package still needs a graph");
    cyxwiz::SequentialModel legacy;
    const auto loaded = importer.ImportCyxModel(folder.string(), legacy, strict);
    Check(loaded.success, "legacy Dense import failed: " + loaded.error_message);
    const auto params = legacy.GetParameters();
    Check(legacy.Size() == 3 && params.size() == 4, "two Dense layers with an intervening ReLU");
    Check(params.at("layer0.weight").ReadData<float>()[0] == 2.0f &&
              params.at("layer2.weight").ReadData<float>()[0] == 10.0f,
          "equal shapes retain numeric layer order");
    Check(params.at("layer0.bias").ReadData<float>()[0] == 0.0f &&
              params.at("layer2.bias").ReadData<float>()[0] == 0.0f,
          "identical biases each retain their own parameter");
}

} // namespace

int main() {
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested test device");
    namespace fs = std::filesystem;

    const fs::path root =
        fs::temp_directory_path() / "cyxwiz_cyxmodel_layernorm_roundtrip";
    const fs::path package_path = root / "layernorm.cyxmodel";
    fs::remove_all(root);
    fs::create_directories(root);
    CheckLegacyDenseStack(root);
    CheckCountProbes(root);
    CheckWriterTotals(root);
#ifdef CYXWIZ_HAS_ONNX_EXPORT
    CheckOnnxParity(root);
    CheckOnnxAttention(root);
#endif

    cyxwiz::SequentialModel source;
    source.Add<cyxwiz::LayerNormModule>(std::vector<int>{4}, 1e-5f, true);
    source.Add<cyxwiz::LinearModule>(4, 2, true);

    const float gamma_values[] = {0.5f, 1.5f, -0.25f, 2.0f};
    const float beta_values[] = {0.1f, -0.2f, 0.3f, -0.4f};
    std::map<std::string, cyxwiz::Tensor> params = source.GetParameters();
    params["layer0.gamma"] =
        cyxwiz::Tensor({4}, gamma_values, cyxwiz::DataType::Float32);
    params["layer0.beta"] =
        cyxwiz::Tensor({4}, beta_values, cyxwiz::DataType::Float32);
    source.SetParameters(params);

    cyxwiz::ExportOptions export_options;
    export_options.format = cyxwiz::ModelFormat::CyxModel;
    export_options.include_graph = true;
    export_options.include_training_history = false;
    export_options.include_optimizer_state = false;

    cyxwiz::ModelExporter exporter;
    const cyxwiz::ExportResult exported = exporter.ExportCyxModel(
        source,
        nullptr,
        nullptr,
        BuildLayerNormGraphJson(),
        package_path.string(),
        export_options);
    Check(exported.success,
          "LayerNorm .cyxmodel export failed: " + exported.error_message);

    cyxwiz::SequentialModel imported;
    cyxwiz::ImportOptions import_options;
    import_options.strict_mode = true;

    cyxwiz::ModelImporter importer;
    const fs::path binary_path = root / "probe.cyxmodel";
    WriteBinaryProbeFixture(binary_path);
    std::string observed_graph;
    const auto package_probe = importer.ProbeFile(package_path.string(), &observed_graph);
    Check(package_probe.valid && package_probe.has_graph && observed_graph == BuildLayerNormGraphJson(),
          "the package probe returns the exported graph from its inventory");
    const cyxwiz::ProbeResult binary_probe =
        importer.ProbeFile(binary_path.string(), &observed_graph);
    Check(observed_graph.empty(), "a legacy header probe clears the previous graph");
    observed_graph = "old graph";
    Check(!importer.ProbeFile((root / "missing.cyxmodel").string(), &observed_graph).valid &&
              observed_graph.empty(), "a failed probe clears the previous graph");
    Check(binary_probe.valid,
          "binary CYXW probe should not require a directory manifest: " +
              binary_probe.error_message);
    Check(binary_probe.model_name == "Binary probe fixture",
          "binary CYXW probe should expose its metadata name");
    Check(binary_probe.format_version == "CYXW v2",
          "binary CYXW probe should expose its format version");
    Check(binary_probe.num_layers == 1,
          "binary CYXW probe should expose its module count");
    Check(binary_probe.num_parameters == 10,
          "binary CYXW probe should count metadata parameters");

    const cyxwiz::ImportResult imported_result = importer.ImportCyxModel(
        package_path.string(),
        imported,
        import_options);
    Check(imported_result.success,
          "LayerNorm .cyxmodel import failed: " +
              imported_result.error_message);
    Check(exported.num_parameters == 18 && exported.total_tensor_bytes == 72 &&
              package_probe.num_parameters == 18 && imported_result.num_parameters == 18,
          "LayerNorm(4) and Linear(4,2) keep all 18 Float32 parameters");
    Check(imported.Size() == 2,
          "LayerNorm .cyxmodel import should rebuild two modules from graph");

    const auto imported_params = imported.GetParameters();
    Check(imported_params.count("layer0.gamma") == 1,
          "imported LayerNorm gamma should exist");
    Check(imported_params.count("layer0.beta") == 1,
          "imported LayerNorm beta should exist");
    const float* imported_gamma =
        imported_params.at("layer0.gamma").Data<float>();
    const float* imported_beta =
        imported_params.at("layer0.beta").Data<float>();
    for (size_t i = 0; i < 4; ++i) {
        CheckNear(imported_gamma[i], gamma_values[i], 1e-6f,
                  "LayerNorm gamma .cyxmodel round-trip");
        CheckNear(imported_beta[i], beta_values[i], 1e-6f,
                  "LayerNorm beta .cyxmodel round-trip");
    }

    fs::remove_all(root);
    std::cout << "CyxModel LayerNorm round-trip test passed\n";
    return 0;
}
