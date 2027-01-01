#include "model_importer.h"
#include "formats/cyxmodel_archive.h"
#include "node_metadata_registry.h"
#include "error_codes.h"
#include "model_graph_compile.h"
#include "model_parameter_count.h"
#include "path_text.h"
#include "sequence_pool_layers.h"
#include "spatial_sequential_head.h"
#include "model_builder.h"
#include "weight_file.h"
#include <cyxwiz/sequential.h>
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <charconv>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <cstring>

namespace cyxwiz {

// Forward declaration
static bool IsCyxwBinaryFormat(const std::string& path);

struct CyxwHeader {
    uint32_t version = 0;
    nlohmann::json metadata;
    size_t num_modules = 0;
    uint64_t num_parameters = 0;
    uint64_t payload_bytes = 0;
    bool complete_inventory = false;
};

// The metadata readers validate each dimension before this product. A scalar
// contains one element. Any empty axis makes the whole tensor empty.
template <typename Dim>
static uint64_t ShapeElements(const std::vector<Dim>& shape) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    uint64_t count = 1;
    for (const auto dim : shape) count = CheckedParameterProduct(count, static_cast<uint64_t>(dim));
    return count;
}

static bool ReadCyxwHeader(std::ifstream& file,
                           CyxwHeader& header,
                           std::string& error) {
    constexpr uint32_t kCyxwMagic = 0x43595857;
    constexpr uint32_t kSupportedVersion = 2;
    constexpr uint64_t kMaxMetadataBytes = 100ULL * 1024ULL * 1024ULL;

    uint32_t magic = 0;
    if (!file.read(reinterpret_cast<char*>(&magic), sizeof(magic))) {
        error = "Truncated CYXW magic";
        return false;
    }
    if (magic != kCyxwMagic) {
        error = "Invalid CYXW magic number";
        return false;
    }

    if (!file.read(reinterpret_cast<char*>(&header.version),
                   sizeof(header.version))) {
        error = "Truncated CYXW version";
        return false;
    }
    if (header.version != kSupportedVersion) {
        error = "Unsupported CYXW format version: " +
                std::to_string(header.version);
        return false;
    }

    uint64_t json_length = 0;
    if (!file.read(reinterpret_cast<char*>(&json_length), sizeof(json_length))) {
        error = "Truncated CYXW metadata length";
        return false;
    }
    if (json_length > kMaxMetadataBytes) {
        error = "CYXW metadata exceeds the 100 MiB safety limit";
        return false;
    }

    const std::streampos metadata_position = file.tellg();
    file.seekg(0, std::ios::end);
    const std::streampos file_end = file.tellg();
    file.seekg(metadata_position);
    if (metadata_position < 0 || file_end < metadata_position ||
        static_cast<uint64_t>(file_end - metadata_position) <
            json_length + sizeof(size_t)) {
        error = "Truncated CYXW metadata";
        return false;
    }

    header.payload_bytes = static_cast<uint64_t>(file_end - metadata_position) - json_length - sizeof(size_t);
    std::string json_text(static_cast<size_t>(json_length), '\0');
    if (!file.read(json_text.data(), static_cast<std::streamsize>(json_length))) {
        error = "Failed to read CYXW metadata";
        return false;
    }

    try {
        header.metadata = nlohmann::json::parse(json_text);
        if (header.metadata.contains("modules")) {
            const auto& modules = header.metadata.at("modules");
            if (!modules.is_array()) throw std::invalid_argument("Expected a CYXW module list");
            header.complete_inventory = true;
            for (const auto& module : modules) {
                if (!module.contains("parameters")) {
                    // Older writers may omit the inventory. A module explicitly
                    // marked parameterless needs no list.
                    if (module.value("has_parameters", true)) header.complete_inventory = false;
                    continue;
                }
                const auto& parameters = module.at("parameters");
                if (!parameters.is_array()) throw std::invalid_argument("Expected a CYXW parameter list");
                for (const auto& parameter : parameters) {
                    const auto shape = ReadParameterShape(parameter.at("shape"));
                    header.num_parameters = CheckedParameterSum(header.num_parameters, ShapeElements(shape));
                }
            }
        }
    } catch (const std::exception& exception) {
        error = std::string("Invalid CYXW metadata JSON: ") + exception.what();
        return false;
    }

    if (!file.read(reinterpret_cast<char*>(&header.num_modules),
                   sizeof(header.num_modules))) {
        error = "Truncated CYXW module count";
        return false;
    }
    if (header.num_modules > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        error = "CYXW module count exceeds int range";
        return false;
    }
    if (header.complete_inventory && header.metadata.at("modules").size() != header.num_modules)
        header.complete_inventory = false;
    return true;
}

static bool IsTrainingOnlyParameter(const std::string& name) {
    return name.find("grad_") != std::string::npos ||
           name.find(".grad") != std::string::npos;
}

// Models saved before TOFIX112 carry an untrained cross-attention and norm3 in
// every decoder-only block. Those blocks no longer have them; their weights
// are skipped when the model being loaded lacks the name.
static bool IsLegacyDecoderCrossAttentionParameter(const std::string& name) {
    for (const char* component : {"cross_attn.", "norm3."}) {
        const size_t at = name.find(component);
        if (at != std::string::npos && (at == 0 || name[at - 1] == '.')) return true;
    }
    return false;
}

// The compile's warnings about extension nodes (TOFIX125 P6): an installed
// extension that is not the one the model was trained with ("is not the one
// this graph was saved with ..."). The weights still load; the user is told.
static std::vector<std::string> ExtensionWarnings(const TrainingConfiguration& config) {
    std::vector<std::string> out;
    for (const auto& issue : config.issues) {
        if (issue.level == IssueLevel::Warning && issue.message.rfind("Extension node '", 0) == 0)
            out.push_back(issue.message);
    }
    return out;
}

// Why a sound model's weights may not fit the model its graph gives: a layer
// whose size follows from how long a sample is (a Flatten), with the data set
// that says it not loaded. Empty for any other model.
static std::string WhatItsDataSetSays(const TrainingConfiguration& config) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio && config.loader_pins.sounds.empty()) return {};
    for (const CompiledLayer& layer : config.layers)
        if (layer.input_shape.empty() && !ReadsAnyStepCount(config, layer.type, layer.parameters) &&
            layer.type != gui::NodeType::Reshape && layer.type != gui::NodeType::View)  // its own settings say it
            return ". '" + layer.name + "' needs the full length of a sample, which is known only with " +
                   (config.dataset_name.empty() ? "its data set" : "the data set '" + config.dataset_name + "'") +
                   " loaded: load it, then open the model again";
    return {};
}

// Helper: Build model architecture from graph JSON
static bool BuildModelFromGraph(
    const std::string& graph_json,
    const std::vector<int64_t>& trained_shape,
    SequentialModel& model,
    std::string& error_message,
    std::vector<std::string>& warnings,
    std::string& data_set_says,
    std::vector<size_t>& picture_shape
) {
    TrainingConfiguration config;
    if (!CompileModelGraph(graph_json, config, error_message, trained_shape)) {
        error_message += WhatItsDataSetSays(config);
        return false;
    }
    data_set_says = WhatItsDataSetSays(config);
    warnings = ExtensionWarnings(config);
    if (UsesSpatialSequentialInput(config)) picture_shape = config.input_shape;
    if (config.RunsOnGraphRuntime()) {
        error_message = "the package holds a graph with branches; it loads as a graph model "
                        "(ModelImporter::ImportExecutableModel), not as a layer stack";
        return false;
    }
    auto built = BuildSequentialFromConfig(config);
    if (!built.ok() || !built.model) {
        // The builder's reason names the node (an extension that cannot
        // create its module, for example "Python is starting for the Python nodes").
        error_message = built.error_message.empty() ? "ModelBuilder could not rebuild model from graph"
                                                    : built.error_message;
        return false;
    }
    model = std::move(*built.model);
    spdlog::info("Built model with {} layers from graph", model.Size());
    return true;
}

ProbeResult ModelImporter::ProbeFile(const std::string& input_path, std::string* graph_json) {
    if (graph_json) graph_json->clear();
    ProbeResult result;

    // Check file exists
    if (!std::filesystem::exists(PathFromText(input_path))) {
        result.valid = false;
        result.error_message = errors::FormatError(
            errors::File::NotFound,
            "File not found: " + input_path);
        return result;
    }

    // Detect format
    result.format = DetectFormat(input_path);

    if (result.format == ModelFormat::Unknown) {
        result.valid = false;
        result.error_message = errors::FormatError(
            errors::File::UnsupportedFormat,
            "Unknown model format");
        return result;
    }

    // Get file size
    if (std::filesystem::is_directory(PathFromText(input_path))) {
        // Directory-based .cyxmodel
        size_t total_size = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(PathFromText(input_path))) {
            if (entry.is_regular_file()) {
                total_size += entry.file_size();
            }
        }
        result.file_size = total_size;
    } else {
        result.file_size = std::filesystem::file_size(PathFromText(input_path));
    }

    // Format-specific probing
    switch (result.format) {
        case ModelFormat::CyxModel: {
            if (IsCyxwBinaryFormat(input_path) && !formats::CyxModelArchive::IsV3(PathFromText(input_path))) {
                std::ifstream file(PathFromText(input_path), std::ios::binary);
                CyxwHeader header;
                std::string error;
                if (!file || !ReadCyxwHeader(file, header, error)) {
                    result.valid = false;
                    result.error_message = errors::FormatError(
                        errors::Serialization::ModelLoadFailed,
                        "Invalid binary .cyxmodel",
                        error);
                    break;
                }

                result.format = ModelFormat::CyxModel;
                result.file_size = std::filesystem::file_size(PathFromText(input_path));
                result.format_version =
                    "CYXW v" + std::to_string(header.version);
                result.num_layers = static_cast<int>(header.num_modules);

                try {
                    if (header.metadata.contains("metadata")) {
                        const auto& metadata = header.metadata["metadata"];
                        result.model_name = metadata.value("name", "");
                        result.author = metadata.value("author", "");
                        result.description = metadata.value("description", "");
                    }

                    if (header.metadata.contains("modules")) {
                        for (const auto& module : header.metadata["modules"]) {
                            result.layer_names.push_back(
                                module.value("name", "Unnamed module"));
                        }
                    }
                    result.num_parameters = header.num_parameters;
                } catch (const std::exception& exception) {
                    result.valid = false;
                    result.error_message = errors::FormatError(
                        errors::Serialization::ModelLoadFailed,
                        "Invalid binary .cyxmodel metadata",
                        exception.what());
                    break;
                }
                result.valid = true;
                break;
            }

            formats::CyxModelFormat cyxmodel;
            result = cyxmodel.Probe(input_path, graph_json);
            break;
        }

        case ModelFormat::Safetensors: {
            // Read safetensors header
            std::ifstream file(PathFromText(input_path), std::ios::binary);
            if (!file) {
                result.valid = false;
                result.error_message = errors::FormatError(
                    errors::File::ReadFailed,
                    "Failed to open file");
                return result;
            }

            // Read header size
            uint64_t header_size = 0;
            file.read(reinterpret_cast<char*>(&header_size), 8);

            if (header_size > 100 * 1024 * 1024) {  // Sanity check: 100MB max header
                result.valid = false;
                result.error_message = errors::FormatError(
                    errors::Serialization::ModelLoadFailed,
                    "Invalid header size");
                return result;
            }

            // Read header JSON
            std::string header_str(header_size, '\0');
            file.read(&header_str[0], header_size);

            try {
                auto header = nlohmann::json::parse(header_str);
                if (!header.is_object()) throw std::invalid_argument("Expected a safetensors header object");
                uint64_t count = 0;

                for (auto& [key, value] : header.items()) {
                    if (key == "__metadata__") {
                        if (value.contains("model_name")) {
                            result.model_name = value["model_name"];
                        }
                        if (value.contains("author")) {
                            result.author = value["author"];
                        }
                        if (value.contains("description")) {
                            result.description = value["description"];
                        }
                    } else {
                        // Tensor entry
                        result.layer_names.push_back(key);

                        auto shape = ReadParameterShape(value.at("shape"));
                        count = CheckedParameterSum(count, ShapeElements(shape));
                        result.layer_shapes[key] = std::move(shape);
                    }
                }

                result.num_parameters = count;
                result.num_layers = static_cast<int>(result.layer_names.size());
                result.format_version = "safetensors";
                result.valid = true;

            } catch (const std::exception& e) {
                result.valid = false;
                result.error_message = errors::FormatError(
                    errors::Serialization::ModelLoadFailed,
                    "Failed to parse header",
                    e.what());
            }
            break;
        }

        case ModelFormat::ONNX:
        case ModelFormat::GGUF:
            result.valid = false;
            result.error_message = errors::FormatError(
                errors::Serialization::ExportFormatUnavailable,
                "Probing not yet implemented for this format");
            break;

        default:
            result.valid = false;
            result.error_message = errors::FormatError(
                errors::File::UnsupportedFormat,
                "Unknown format");
            break;
    }

    return result;
}

ImportResult ModelImporter::Import(
    const std::string& input_path,
    SequentialModel& model,
    const ImportOptions& options,
    ProgressCallback progress_cb
) {
    auto start_time = std::chrono::steady_clock::now();

    // Detect format
    ModelFormat format = DetectFormat(input_path);

    ImportResult result;

    switch (format) {
        case ModelFormat::CyxModel:
            result = ImportCyxModel(input_path, model, options, progress_cb);
            break;

        case ModelFormat::Safetensors:
            result = ImportSafetensors(input_path, model, options, progress_cb);
            break;

        case ModelFormat::ONNX:
            result = ImportONNX(input_path, model, options, progress_cb);
            break;

        case ModelFormat::GGUF:
            result = ImportGGUF(input_path, model, options, progress_cb);
            break;

        default:
            result.success = false;
            result.error_message = "Unknown or unsupported model format";
            return result;
    }

    auto end_time = std::chrono::steady_clock::now();
    result.load_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count();

    return result;
}

// Import from binary CYXW format
ImportResult ModelImporter::ImportCyxModelBinary(
    const std::string& input_path,
    SequentialModel& model,
    const ImportOptions& /*options*/,
    ProgressCallback progress_cb
) {
    ImportResult result;

    if (progress_cb) progress_cb(0, 5, "Reading binary .cyxmodel file...");

    try {
        std::ifstream file(PathFromText(input_path), std::ios::binary);
        if (!file) {
            result.error_message = "Failed to open file: " + input_path;
            return result;
        }

        CyxwHeader header;
        std::string header_error;
        if (!ReadCyxwHeader(file, header, header_error)) {
            result.error_message = header_error;
            return result;
        }

        if (progress_cb) progress_cb(1, 5, "Reading metadata...");
        const auto& meta = header.metadata;

        // Extract model info
        if (meta.contains("metadata")) {
            result.model_name = meta["metadata"].value("name", "");
        }
        result.format_version = "CYXW v2";

        const size_t num_modules = header.num_modules;
        uint64_t remaining = header.payload_bytes;
        // At least one byte per element, even for UInt8. Avoid building a
        // layer from a large header that has no corresponding stored data.
        if (header.num_parameters > remaining)
            throw std::runtime_error("CYXW parameter count exceeds available data");
        const auto read = [&](void* destination, uint64_t bytes) {
            if (!bytes) return;
            if (bytes > remaining || !file.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes)))
                throw std::runtime_error("Truncated CYXW parameter data");
            remaining -= bytes;
        };

        if (progress_cb) progress_cb(2, 5, "Building model from metadata...");

        // Build model architecture from metadata if model is empty
        if (model.Size() == 0 && meta.contains("modules")) {
            for (const auto& mod_json : meta["modules"]) {
                if (!mod_json.value("has_parameters", false)) {
                    // Activation layer - try to infer from name
                    std::string name = mod_json.value("name", "");
                    if (name.find("ReLU") != std::string::npos) {
                        model.Add<ReLUModule>();
                    } else if (name.find("Sigmoid") != std::string::npos) {
                        model.Add<SigmoidModule>();
                    } else if (name.find("Tanh") != std::string::npos) {
                        model.Add<TanhModule>();
                    } else if (name.find("Softmax") != std::string::npos) {
                        model.Add<SoftmaxModule>();
                    } else if (name.find("Dropout") != std::string::npos) {
                        model.Add<DropoutModule>(0.5f);
                    }
                } else if (mod_json.contains("parameters")) {
                    // Linear layer - get shape from parameters
                    auto& params = mod_json["parameters"];
                    for (const auto& p : params) {
                        if (p["name"] == "weight" && p.contains("shape")) {
                            const auto& shape = p["shape"];
                            if (shape.size() == 2) {
                                // ReadCyxwHeader checked the signed dimensions and their product.
                                const auto out = shape[0].get<uint64_t>();
                                const auto in = shape[1].get<uint64_t>();
                                if (!in || !out || in > (std::numeric_limits<size_t>::max)() ||
                                    out > (std::numeric_limits<size_t>::max)())
                                    throw std::runtime_error("Invalid CYXW Linear dimensions");
                                model.Add<LinearModule>(static_cast<size_t>(in), static_cast<size_t>(out), true);
                                break;
                            }
                        }
                    }
                }
            }
            spdlog::info("Built model with {} layers from binary metadata", model.Size());
        }

        if (progress_cb) progress_cb(3, 5, "Loading weights...");

        // Verify module count matches
        if (num_modules != model.Size()) {
            result.warnings.push_back("Module count mismatch: file has " +
                std::to_string(num_modules) + ", model has " + std::to_string(model.Size()));
        }

        // Load weights into model
        for (size_t i = 0; i < num_modules; ++i) {
            size_t num_params;
            read(&num_params, sizeof(num_params));

            std::map<std::string, Tensor> params;
            for (size_t j = 0; j < num_params; ++j) {
                // Read parameter name
                size_t name_len;
                read(&name_len, sizeof(name_len));
                if (name_len > remaining) throw std::runtime_error("Truncated CYXW parameter name");
                std::string name(name_len, '\0');
                read(name.data(), name_len);

                // Read tensor shape
                size_t ndims;
                read(&ndims, sizeof(ndims));
                if (ndims > remaining / sizeof(size_t)) throw std::runtime_error("Truncated CYXW parameter shape");
                std::vector<size_t> shape(ndims);
                read(shape.data(), ndims * sizeof(size_t));

                // Read dtype
                DataType dtype;
                read(&dtype, sizeof(dtype));

                // Read data
                size_t num_bytes;
                read(&num_bytes, sizeof(num_bytes));
                size_t element_bytes;
                switch (dtype) {
                    case DataType::Float32: case DataType::Int32: element_bytes = 4; break;
                    case DataType::Float64: case DataType::Int64: element_bytes = 8; break;
                    case DataType::UInt8: element_bytes = 1; break;
                    default: throw std::runtime_error("Unknown CYXW parameter dtype");
                }
                const uint64_t elements = ShapeElements(shape);
                if (num_bytes > remaining || CheckedParameterProduct(elements, element_bytes) != num_bytes)
                    throw std::runtime_error("CYXW tensor byte count mismatch for " + name);

                Tensor tensor(shape, dtype);
                if (num_bytes) read(tensor.MutableData(), num_bytes);

                params[name] = std::move(tensor);
                result.layer_names.push_back("layer_" + std::to_string(i) + "." + name);
                result.num_parameters = CheckedParameterSum(result.num_parameters, elements);
            }

            // Set parameters on model module
            if (i < model.Size()) {
                auto* module = model.GetModule(i);
                if (module && module->HasParameters()) {
                    module->SetParameters(params);
                }
            }
        }

        if (header.complete_inventory && header.num_parameters != result.num_parameters)
            throw std::runtime_error("CYXW parameter count mismatch between metadata and tensor data");
        if (model.Size() > static_cast<size_t>((std::numeric_limits<int>::max)()))
            throw std::overflow_error("CYXW layer count exceeds int range");
        if (progress_cb) progress_cb(4, 5, "Finalizing...");

        result.success = true;
        result.num_layers = static_cast<int>(model.Size());

        if (progress_cb) progress_cb(5, 5, "Import complete!");

        spdlog::info("Imported binary model: {} ({} layers)", input_path, result.num_layers);

    } catch (const std::exception& e) {
        result.error_message = std::string("Import failed: ") + e.what();
        spdlog::error("ImportCyxModelBinary: {}", result.error_message);
    }

    return result;
}

ImportResult ModelImporter::ImportCyxModel(
    const std::string& input_path,
    SequentialModel& model,
    const ImportOptions& options,
    ProgressCallback progress_cb,
    formats::CyxModelServingAssets* serving
) {
    if (serving) *serving = {};
    // Check if this is binary format
    if (IsCyxwBinaryFormat(input_path) && !formats::CyxModelArchive::IsV3(PathFromText(input_path))) {
        spdlog::info("Detected binary CYXW format: {}", input_path);
        return ImportCyxModelBinary(input_path, model, options, progress_cb);
    }

    ImportResult result;

    if (progress_cb) progress_cb(0, 5, "Reading .cyxmodel file...");

    try {
        formats::CyxModelFormat cyxmodel;

        ModelManifest manifest;
        std::string graph_json;
        TrainingConfig config;
        TrainingHistory history;
        std::map<std::string, std::vector<uint8_t>> weights;
        std::map<std::string, std::vector<int64_t>> weight_shapes;
        std::map<std::string, TensorDType> weight_dtypes;
        std::map<std::string, std::vector<uint8_t>> optimizer_state;

        TrainingHistory* history_ptr = options.load_training_history ? &history : nullptr;
        std::map<std::string, std::vector<uint8_t>>* opt_state_ptr =
            options.load_optimizer_state ? &optimizer_state : nullptr;

        bool success = cyxmodel.Extract(
            input_path,
            manifest,
            graph_json,
            config,
            history_ptr,
            weights,
            weight_shapes,
            opt_state_ptr,
            options,
            &weight_dtypes,
            serving
        );

        if (!success) {
            result.success = false;
            result.error_message = cyxmodel.GetLastError();
            last_error_ = result.error_message;
            return result;
        }

        if (progress_cb) progress_cb(1, 5, "Building model architecture...");

        // Build model architecture from graph (if available)
        bool model_built = false;
        std::string data_set_says;
        if (!graph_json.empty()) {
            std::string build_error;
            std::vector<std::string> extension_warnings;
            std::vector<size_t> picture_shape;
            if (!BuildModelFromGraph(graph_json, config.input_shape, model, build_error, extension_warnings, data_set_says,
                                     picture_shape)) {
                // A saved architecture is authoritative. Shape guessing can replace
                // a transformer with unrelated Dense layers and obscure the cause.
                result.success = false;
                result.error_message = "Could not build model from graph: " + build_error;
                last_error_ = result.error_message;
                spdlog::error("{}", result.error_message);
                return result;
            } else {
                model_built = true;
                if (serving) serving->picture_shape = std::move(picture_shape);
                result.warnings.insert(result.warnings.end(), extension_warnings.begin(),
                                       extension_warnings.end());
            }
        } else {
            spdlog::warn("No graph.cyxgraph found - model architecture cannot be rebuilt");
            result.warnings.push_back("No graph data - model architecture not available");
        }

        if (!model_built && formats::CyxModelArchive::IsV3(PathFromText(input_path))) {
            result.success=false;
            result.error_message="CYXW v3 model import requires a saved graph; weights-only packages cannot reconstruct architecture";
            last_error_=result.error_message;
            return result;
        }

        // Legacy packages without graphs retain their documented compatibility path.
        if (!model_built && !weight_shapes.empty()) {
            spdlog::info("Building model from weight shapes (graph unavailable)");

            // The legacy stack has Dense layers in numeric order, with a
            // ReLU between them. Equal shapes and identical bytes (e.g. zero
            // biases) do not identify which layer a parameter belongs to.
            std::map<int, std::string> dense_layers;
            for (const auto& [name, shape] : weight_shapes) {
                if (shape.size() != 2 || !name.ends_with(".weight")) continue;
                const auto layer = name.rfind("layer");
                if (layer == std::string::npos) continue;
                const auto dot = name.size() - 7;
                int index = 0;
                const auto parsed = std::from_chars(name.data() + layer + 5, name.data() + dot, index);
                if (parsed.ec != std::errc{} || parsed.ptr != name.data() + dot || index < 0) continue;
                if (!dense_layers.emplace(index, name.substr(0, dot)).second)
                    throw std::runtime_error("Duplicate legacy Dense layer index " + std::to_string(index));
            }

            if (!dense_layers.empty()) {
                decltype(weights) remapped_weights;
                decltype(weight_shapes) remapped_shapes;
                decltype(weight_dtypes) remapped_dtypes;
                for (const auto& [index, prefix] : dense_layers) {
                    if (index != dense_layers.begin()->first) model.Add<ReLUModule>();
                    const auto target = "layer" + std::to_string(model.Size());
                    const auto& shape = weight_shapes.at(prefix + ".weight");
                    model.Add<LinearModule>(shape[1], shape[0]);

                    for (const char* suffix : {".weight", ".bias"}) {
                        const auto source = prefix + suffix;
                        auto it = weights.find(source);
                        if (it == weights.end()) continue;  // strict validation checks missing biases below
                        const auto name = target + suffix;
                        remapped_weights.emplace(name, std::move(it->second));
                        remapped_shapes.emplace(name, std::move(weight_shapes.at(source)));
                        remapped_dtypes.emplace(name, weight_dtypes.at(source));
                    }
                }
                weights = std::move(remapped_weights);
                weight_shapes = std::move(remapped_shapes);
                weight_dtypes = std::move(remapped_dtypes);
                spdlog::info("Built model with {} layers from weight shapes", model.Size());
            }
        }

        if (progress_cb) progress_cb(2, 5, "Validating model architecture...");

        // Validate model architecture matches weights (skip if no layers built)
        if (options.strict_mode && model.Size() > 0) {
            std::string validation_error;
            if (!ValidateModelArchitecture(model, weight_shapes, validation_error)) {
                result.success = false;
                result.error_message = validation_error;
                last_error_ = validation_error;
                return result;
            }
        }

        if (progress_cb) progress_cb(3, 5, "Loading weights...");

        // Populate model with weights
        if (!PopulateModelWeights(model, weights, weight_shapes, options, result.warnings, &weight_dtypes)) {
            last_error_ += data_set_says;
            result.success = false;
            result.error_message = last_error_;
            return result;
        }

        if (progress_cb) progress_cb(4, 5, "Finalizing...");

        // Populate result
        result.success = true;
        result.model_name = manifest.model_name;
        result.model_family = manifest.model_family;
        result.format_version = manifest.version;
        result.supports_bert_encoder = manifest.supports_bert_encoder;
        result.bert_encoder_task = manifest.bert_encoder_task;
        result.bert_encoder_input_kind = manifest.bert_encoder_input_kind;
        result.bert_encoder_output_contract =
            manifest.bert_encoder_output_contract;
        result.bert_encoder_has_attention_mask =
            manifest.bert_encoder_has_attention_mask;
        result.bert_encoder_requires_token_type_ids =
            manifest.bert_encoder_requires_token_type_ids;
        result.num_parameters = manifest.num_parameters;
        result.num_layers = static_cast<int>(model.Size());  // Use actual model size

        // Collect layer names
        for (const auto& [name, _] : weights) {
            result.layer_names.push_back(name);
        }

        if (progress_cb) progress_cb(5, 5, "Import complete!");

        spdlog::info("Imported model from {} ({} parameters, {} layers)",
                     input_path, result.num_parameters, result.num_layers);

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("Import failed: ") + e.what();
        last_error_ = result.error_message;
        spdlog::error("Model import failed: {}", e.what());
    }

    return result;
}

ImportResult ModelImporter::ImportExecutableModel(
    const std::string& input_path,
    std::shared_ptr<IExecutableModel>& model,
    const ImportOptions& options,
    ProgressCallback progress_cb
) {
    ImportResult result;
    model.reset();
    const auto fail = [&](const std::string& message) {
        result.success = false;
        result.error_message = message;
        last_error_ = message;
        spdlog::error("{}", message);
        return result;
    };
    if (progress_cb) progress_cb(0, 4, "Reading .cyxmodel file...");
    try {
        if (!formats::CyxModelArchive::IsV3(PathFromText(input_path)))
            return fail("a model with its graph is read from a CyxWiz package (CYXW v3); '" + input_path +
                        "' is not one");
        formats::CyxModelFormat cyxmodel;
        ModelManifest manifest;
        std::string graph_json;
        TrainingConfig trained;
        std::map<std::string, std::vector<uint8_t>> weights;
        std::map<std::string, std::vector<int64_t>> weight_shapes;
        std::map<std::string, TensorDType> weight_dtypes;
        if (!cyxmodel.Extract(input_path, manifest, graph_json, trained, nullptr, weights, weight_shapes, nullptr,
                              options, &weight_dtypes))
            return fail(cyxmodel.GetLastError());
        if (graph_json.empty()) return fail("the package has no graph to rebuild the model from");

        if (progress_cb) progress_cb(1, 4, "Building model from its graph...");
        TrainingConfiguration config;
        std::string build_error;
        if (!CompileModelGraph(graph_json, config, build_error, trained.input_shape))
            return fail("Could not build model from graph: " + build_error + WhatItsDataSetSays(config));
        for (auto& warning : ExtensionWarnings(config)) result.warnings.push_back(std::move(warning));
        auto built = BuildExecutableFromConfig(config);
        if (!built.ok() || !built.model)
            return fail("Could not build model from graph: " + built.error_message);

        if (progress_cb) progress_cb(2, 4, "Loading weights...");
        if (options.strict_mode) {
            std::string validation_error;
            if (!ValidateModelArchitecture(*built.model, weight_shapes, validation_error)) return fail(validation_error);
        }
        if (!PopulateModelWeights(*built.model, weights, weight_shapes, options, result.warnings, &weight_dtypes)) {
            last_error_ += WhatItsDataSetSays(config);
            result.success = false;
            result.error_message = last_error_;
            return result;
        }

        result.success = true;
        result.model_name = manifest.model_name;
        result.model_family = manifest.model_family;
        result.format_version = manifest.version;
        result.num_parameters = manifest.num_parameters;
        result.num_layers = static_cast<int>(built.model->LayerCount());
        for (const auto& [name, _] : weights) result.layer_names.push_back(name);
        model = std::shared_ptr<IExecutableModel>(std::move(built.model));
        if (progress_cb) progress_cb(4, 4, "Import complete!");
        spdlog::info("Imported {} from {} ({} parameters, {} layers)",
                     config.RunsOnGraphRuntime() ? "a graph model" : "a layer stack", input_path, result.num_parameters,
                     result.num_layers);
    } catch (const std::exception& e) {
        model.reset();
        return fail(std::string("Import failed: ") + e.what());
    }
    return result;
}

ImportResult ModelImporter::ImportONNX(
    const std::string& /*input_path*/,
    SequentialModel& /*model*/,
    const ImportOptions& /*options*/,
    ProgressCallback /*progress_cb*/
) {
    ImportResult result;

#ifdef CYXWIZ_HAS_ONNX
    // TODO: Implement ONNX import using onnxruntime
    if (progress_cb) progress_cb(0, 1, "ONNX import not yet implemented");
    result.success = false;
    result.error_message = "ONNX import is planned but not yet implemented";
#else
    result.success = false;
    result.error_message = "ONNX support not compiled. Build with CYXWIZ_ENABLE_ONNX=ON";
#endif

    last_error_ = result.error_message;
    return result;
}

ImportResult ModelImporter::ImportSafetensors(
    const std::string& input_path,
    SequentialModel& model,
    const ImportOptions& options,
    ProgressCallback progress_cb
) {
    ImportResult result;

    if (progress_cb) progress_cb(0, 3, "Reading safetensors file...");

    try {
        // The shared weight-file reader checks the header, the offsets and
        // each tensor's type; float tensors arrive as float32.
        weight_file::WeightFile file;
        std::string read_error;
        if (!weight_file::Read(input_path, file, read_error)) {
            result.success = false;
            result.error_message = "Safetensors import failed: " + read_error;
            last_error_ = result.error_message;
            return result;
        }

        if (progress_cb) progress_cb(1, 3, "Parsing tensor metadata...");

        std::map<std::string, std::vector<uint8_t>> weights;
        std::map<std::string, std::vector<int64_t>> weight_shapes;
        uint64_t count = 0;
        for (const auto& entry : file.entries) {
            // A zero axis can leave a valid empty buffer even when another
            // dimension does not fit the signed model shape.
            for (const auto dim : entry.shape) {
                if (!std::in_range<int64_t>(dim))
                    throw std::invalid_argument("Tensor dimension exceeds int64 range for " + entry.name);
            }
            if (!entry.is_float) {
                result.warnings.push_back("Tensor '" + entry.name + "' is " + entry.dtype +
                                          ", not a float tensor; it was not loaded");
                continue;
            }
            count = CheckedParameterSum(count, entry.values.size());
            std::vector<uint8_t> bytes(entry.values.size() * sizeof(float));
            if (!bytes.empty()) std::memcpy(bytes.data(), entry.values.data(), bytes.size());
            weights[entry.name] = std::move(bytes);
            weight_shapes[entry.name] = std::vector<int64_t>(entry.shape.begin(), entry.shape.end());
            result.layer_names.push_back(entry.name);
        }

        if (progress_cb) progress_cb(2, 3, "Loading weights into model...");

        // Populate model weights
        if (!PopulateModelWeights(model, weights, weight_shapes, options, result.warnings)) {
            result.success = false;
            result.error_message = last_error_;
            return result;
        }

        // Get metadata if available
        if (const auto name = file.metadata.find("model_name"); name != file.metadata.end()) {
            result.model_name = name->second;
        }

        if (progress_cb) progress_cb(3, 3, "Import complete!");

        result.success = true;
        result.format_version = "safetensors";
        result.num_layers = static_cast<int>(weights.size());

        result.num_parameters = count;

        spdlog::info("Imported model from safetensors: {} ({} tensors)",
                     input_path, weights.size());

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("Safetensors import failed: ") + e.what();
        last_error_ = result.error_message;
        spdlog::error("Safetensors import failed: {}", e.what());
    }

    return result;
}

ImportResult ModelImporter::ImportGGUF(
    const std::string& /*input_path*/,
    SequentialModel& /*model*/,
    const ImportOptions& /*options*/,
    ProgressCallback progress_cb
) {
    ImportResult result;

    if (progress_cb) progress_cb(0, 1, "GGUF import...");

    result.success = false;
    result.error_message = "GGUF import is planned for future release";
    last_error_ = result.error_message;

    return result;
}

std::optional<std::string> ModelImporter::ExtractGraph(const std::string& input_path) {
    if (DetectFormat(input_path) != ModelFormat::CyxModel) {
        last_error_ = "Graph extraction only supported for .cyxmodel files";
        return std::nullopt;
    }

    formats::CyxModelFormat cyxmodel;
    std::string graph_json = cyxmodel.ExtractGraphOnly(input_path);

    if (graph_json.empty()) {
        last_error_ = cyxmodel.GetLastError();
        return std::nullopt;
    }

    return graph_json;
}

std::optional<TrainingHistory> ModelImporter::ExtractHistory(const std::string& input_path) {
    if (DetectFormat(input_path) != ModelFormat::CyxModel) {
        last_error_ = "History extraction only supported for .cyxmodel files";
        return std::nullopt;
    }

    // Use the full Extract method with only history enabled
    formats::CyxModelFormat cyxmodel;

    ModelManifest manifest;
    std::string graph_json;
    TrainingConfig config;
    TrainingHistory history;
    std::map<std::string, std::vector<uint8_t>> weights;
    std::map<std::string, std::vector<int64_t>> weight_shapes;

    ImportOptions options;
    options.load_training_history = true;
    options.load_optimizer_state = false;

    bool success = cyxmodel.Extract(
        input_path,
        manifest,
        graph_json,
        config,
        &history,
        weights,
        weight_shapes,
        nullptr,
        options
    );

    if (!success) {
        last_error_ = cyxmodel.GetLastError();
        return std::nullopt;
    }

    if (history.loss_history.empty() && history.accuracy_history.empty()) {
        last_error_ = "No training history found in model";
        return std::nullopt;
    }

    return history;
}

std::vector<ModelFormat> ModelImporter::GetSupportedFormats() {
    std::vector<ModelFormat> formats = {
        ModelFormat::CyxModel,
        ModelFormat::Safetensors
    };

#ifdef CYXWIZ_HAS_ONNX
    formats.push_back(ModelFormat::ONNX);
#endif

    return formats;
}

bool ModelImporter::IsFormatSupported(ModelFormat format) {
    switch (format) {
        case ModelFormat::CyxModel:
            return true;
        case ModelFormat::Safetensors:
            return true;
        case ModelFormat::ONNX:
#ifdef CYXWIZ_HAS_ONNX
            return true;
#else
            return false;
#endif
        case ModelFormat::GGUF:
            return false;
        default:
            return false;
    }
}

ModelFormat ModelImporter::DetectFormat(const std::string& path) {
    const std::filesystem::path p = PathFromText(path);

    // Check if it's a directory (directory-based .cyxmodel)
    if (std::filesystem::is_directory(p)) {
        // Check for manifest.json inside
        if (std::filesystem::exists(p / "manifest.json")) {
            return ModelFormat::CyxModel;
        }
        return ModelFormat::Unknown;
    }

    // Check extension
    std::string ext = p.extension().string();
    ModelFormat format = GetFormatFromExtension(ext);

    if (format != ModelFormat::Unknown) {
        return format;
    }

    // Try magic bytes detection
    std::ifstream file(PathFromText(path), std::ios::binary);
    if (!file) {
        return ModelFormat::Unknown;
    }

    char magic[8];
    file.read(magic, 8);

    // GGUF magic: "GGUF"
    if (std::strncmp(magic, "GGUF", 4) == 0) {
        return ModelFormat::GGUF;
    }

    // ZIP magic (for .cyxmodel): PK\x03\x04
    if (magic[0] == 'P' && magic[1] == 'K' && magic[2] == 0x03 && magic[3] == 0x04) {
        return ModelFormat::CyxModel;
    }

    // CYXW magic (binary .cyxmodel): 0x43595857
    if (magic[0] == 'W' && magic[1] == 'X' && magic[2] == 'Y' && magic[3] == 'C') {
        return ModelFormat::CyxModel;  // Binary variant of CyxModel
    }

    return ModelFormat::Unknown;
}

// Check if a file is binary CYXW format
static bool IsCyxwBinaryFormat(const std::string& path) {
    if (std::filesystem::is_directory(PathFromText(path))) return false;

    std::ifstream file(PathFromText(path), std::ios::binary);
    if (!file) return false;

    uint32_t magic;
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    return magic == 0x43595857;  // "CYXW"
}

Tensor ModelImporter::BytesToTensor(
    const std::vector<uint8_t>& data,
    const std::vector<int64_t>& shape,
    TensorDType dtype
) {
    // Convert shape to size_t vector
    std::vector<size_t> tensor_shape;
    tensor_shape.reserve(shape.size());
    for (int64_t dim : shape) {
        tensor_shape.push_back(static_cast<size_t>(dim));
    }

    // Map TensorDType to DataType
    DataType data_type = DataType::Float32;
    switch (dtype) {
        case TensorDType::Float32: data_type = DataType::Float32; break;
        case TensorDType::Float64: data_type = DataType::Float64; break;
        case TensorDType::Int32: data_type = DataType::Int32; break;
        case TensorDType::Int64: data_type = DataType::Int64; break;
        case TensorDType::UInt8: data_type = DataType::UInt8; break;
        default: data_type = DataType::Float32; break;
    }

    // Create tensor with data
    return Tensor(tensor_shape, data.data(), data_type);
}

template <typename Model>
bool ModelImporter::PopulateModelWeights(
    Model& model,
    const std::map<std::string, std::vector<uint8_t>>& weights,
    const std::map<std::string, std::vector<int64_t>>& shapes,
    const ImportOptions& options,
    std::vector<std::string>& warnings,
    const std::map<std::string, TensorDType>* dtypes
) {
    // Get current model parameters
    auto model_params = model.GetParameters();

    // Build weight tensors
    std::map<std::string, Tensor> new_params;
    size_t legacy_skipped = 0;

    for (const auto& [name, data] : weights) {
        if (IsTrainingOnlyParameter(name)) {
            continue;
        }
        auto shape_it = shapes.find(name);
        if (shape_it == shapes.end()) {
            last_error_ = "Missing shape for weight: " + name;
            return false;
        }

        // Check if model has this parameter
        auto model_param_it = model_params.find(name);
        if (model_param_it == model_params.end() && IsLegacyDecoderCrossAttentionParameter(name)) {
            ++legacy_skipped;
            continue;
        }
        if (model_param_it == model_params.end()) {
            if (options.strict_mode) {
                last_error_ = "Model does not have parameter: " + name;
                return false;
            } else {
                warnings.push_back("Skipping unknown parameter: " + name);
                continue;
            }
        }

        // Check shape compatibility
        const auto& expected_shape = model_param_it->second.Shape();
        const auto& loaded_shape = shape_it->second;

        bool shape_match = (expected_shape.size() == loaded_shape.size());
        if (shape_match) {
            for (size_t i = 0; i < expected_shape.size(); ++i) {
                if (expected_shape[i] != static_cast<size_t>(loaded_shape[i])) {
                    shape_match = false;
                    break;
                }
            }
        }

        if (!shape_match && !options.allow_shape_mismatch) {
            std::string msg = "Shape mismatch for " + name + ": expected [";
            for (size_t i = 0; i < expected_shape.size(); ++i) {
                msg += std::to_string(expected_shape[i]);
                if (i < expected_shape.size() - 1) msg += ", ";
            }
            msg += "], got [";
            for (size_t i = 0; i < loaded_shape.size(); ++i) {
                msg += std::to_string(loaded_shape[i]);
                if (i < loaded_shape.size() - 1) msg += ", ";
            }
            msg += "]";

            if (options.strict_mode) {
                last_error_ = msg;
                return false;
            } else {
                warnings.push_back(msg);
                continue;
            }
        }

        // Create tensor (assume float32 for now)
        Tensor tensor = BytesToTensor(data, loaded_shape, dtypes ? dtypes->at(name) : TensorDType::Float32);
        new_params[name] = std::move(tensor);
    }

    if (legacy_skipped > 0) {
        warnings.push_back("Skipped " + std::to_string(legacy_skipped) +
                           " unused decoder cross-attention weights saved by an older version");
    }

    // Apply weights to model
    model.SetParameters(new_params);

    return true;
}

template <typename Model>
bool ModelImporter::ValidateModelArchitecture(
    Model& model,
    const std::map<std::string, std::vector<int64_t>>& weight_shapes,
    std::string& error_message
) {
    auto model_params = model.GetParameters();

    // Check all weights have corresponding model parameters
    for (const auto& [name, shape] : weight_shapes) {
        if (IsTrainingOnlyParameter(name)) {
            continue;
        }
        if (model_params.find(name) == model_params.end() &&
            !IsLegacyDecoderCrossAttentionParameter(name)) {
            error_message = "Model missing parameter: " + name;
            return false;
        }
    }

    // Check all model parameters have corresponding weights
    for (const auto& [name, tensor] : model_params) {
        if (IsTrainingOnlyParameter(name)) {
            continue;
        }
        if (weight_shapes.find(name) == weight_shapes.end()) {
            error_message = "Weights missing parameter: " + name;
            return false;
        }
    }

    return true;
}

} // namespace cyxwiz
