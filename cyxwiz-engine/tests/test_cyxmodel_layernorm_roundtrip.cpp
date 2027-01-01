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
        if (!grid) {
            std::string error;
            const bool valid = writer.ValidateForExport(model, ModelFormat::ONNX, error);
            Check(valid, name + " validation: " + error);
        }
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
