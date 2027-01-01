#include "model_exporter.h"
#include "model_parameter_count.h"
#include "error_codes.h"
#include "training_executor.h"
#include "node_executors/tree_model_artifact.h"
#include "graph_model.h"
#include "model_graph_compile.h"
#include "guarded_extension_module.h"
#include <spdlog/spdlog.h>
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <nlohmann/json.hpp>

#ifdef CYXWIZ_HAS_ONNX_EXPORT
#include <cyxwiz/activation.h>
#include <onnx/onnx_pb.h>
#include <cmath>
#include <span>
#include <typeinfo>
#endif

namespace cyxwiz {

namespace {

int ExportLayerCount(size_t layers) {
    if (layers > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::overflow_error("Model layer count exceeds the export format limit");
    return static_cast<int>(layers);
}

int64_t ExportDimension(size_t dim) {
    if (dim > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()))
        throw std::overflow_error("Tensor dimension exceeds the export shape limit");
    return static_cast<int64_t>(dim);
}

// Tensor checks the individual shape and byte products. Check the running
// sums separately because a model can fit one limit and exceed the other.
size_t CountExportTensor(ExportResult& result, const Tensor& tensor) {
    const uint64_t count = CheckedParameterSum(result.num_parameters, tensor.NumElements());
    const size_t bytes = tensor.NumBytes();
    if (bytes > (std::numeric_limits<size_t>::max)() - result.total_tensor_bytes)
        throw std::overflow_error("Model tensor byte count exceeds the export limit");
    result.num_parameters = count;
    result.total_tensor_bytes += bytes;
    return bytes;
}

struct InferredSequenceConfig {
    bool enabled = false;
    bool batch_first = true;
    bool create_causal_lm_targets = false;
    size_t max_sequence_length = 0;
    int64_t word_pad_id = 0;
    int64_t pos_pad_id = 0;
    int64_t tag_ignore_index = -100;
    int64_t target_ignore_index = -100;
    std::string token_vocab_path;
    std::string pos_vocab_path;
    std::string tag_vocab_path;
};

struct InferredBertEncoderConfig {
    bool detected = false;
    bool supported = false;
    std::string task;
    std::string input_kind;
    std::string output_contract;
    bool has_attention_mask = false;
    bool requires_token_type_ids = false;
};

bool LooksLikeTokenizerParams(const nlohmann::json& params) {
    return params.contains("tokenizer_type") ||
           params.contains("method") ||
           params.contains("vocab_file") ||
           params.contains("model_file") ||
           params.contains("text_col") ||
           params.contains("text_column") ||
           params.contains("max_length") ||
           params.contains("min_word_freq") ||
           params.contains("max_vocab_size");
}

void CopyParamIfPresent(nlohmann::json& target,
                        const nlohmann::json& params,
                        const char* key) {
    if (!params.contains(key)) {
        return;
    }
    target[key] = params[key];
}

bool InferTextTokenizerAssetsFromGraph(
    const std::string& graph_json,
    std::string& out_config_json,
    std::string& out_vocab_path,
    std::string& out_model_path
) {
    out_config_json.clear();
    out_vocab_path.clear();
    out_model_path.clear();

    if (graph_json.empty()) {
        return false;
    }

    try {
        const auto graph = nlohmann::json::parse(graph_json);
        if (!graph.contains("nodes") || !graph["nodes"].is_array()) {
            return false;
        }

        nlohmann::json package_config;
        package_config["version"] = "1.0";
        package_config["source"] = "graph";
        package_config["effective"] = nlohmann::json::object();
        package_config["nodes"] = nlohmann::json::array();

        bool found = false;
        std::string candidate_vocab_path;
        std::string candidate_model_path;

        for (const auto& node : graph["nodes"]) {
            if (!node.contains("parameters") || !node["parameters"].is_object()) {
                continue;
            }

            const auto& params = node["parameters"];
            if (!LooksLikeTokenizerParams(params)) {
                continue;
            }

            found = true;

            nlohmann::json node_record;
            if (node.contains("id")) {
                node_record["id"] = node["id"];
            }
            if (node.contains("name")) {
                node_record["name"] = node["name"];
            }
            node_record["parameters"] = params;
            package_config["nodes"].push_back(std::move(node_record));

            auto& effective = package_config["effective"];
            CopyParamIfPresent(effective, params, "method");
            CopyParamIfPresent(effective, params, "tokenizer_type");
            CopyParamIfPresent(effective, params, "max_length");
            CopyParamIfPresent(effective, params, "lowercase");
            CopyParamIfPresent(effective, params, "min_word_freq");
            CopyParamIfPresent(effective, params, "max_vocab_size");
            CopyParamIfPresent(effective, params, "pad_value");
            CopyParamIfPresent(effective, params, "text_col");
            CopyParamIfPresent(effective, params, "text_column");
            CopyParamIfPresent(effective, params, "label_col");
            CopyParamIfPresent(effective, params, "label_column");
            CopyParamIfPresent(effective, params, "vocab_file");
            CopyParamIfPresent(effective, params, "model_file");

            if (params.contains("vocab_file") &&
                params["vocab_file"].is_string() &&
                !params["vocab_file"].get<std::string>().empty()) {
                candidate_vocab_path = params["vocab_file"].get<std::string>();
            }
            if (params.contains("model_file") &&
                params["model_file"].is_string() &&
                !params["model_file"].get<std::string>().empty()) {
                candidate_model_path = params["model_file"].get<std::string>();
            }
        }

        if (!found) {
            return false;
        }

        if (!candidate_vocab_path.empty()) {
            package_config["effective"]["vocab_file_packaged"] =
                "tokenizer/vocab.txt";
            if (std::filesystem::exists(candidate_vocab_path)) {
                out_vocab_path = candidate_vocab_path;
            } else {
                package_config["effective"]["vocab_file_packaged"] = nullptr;
                package_config["effective"]["vocab_file_package_warning"] =
                    "Original vocab_file path did not exist at export time";
            }
        }

        if (!candidate_model_path.empty()) {
            package_config["effective"]["model_file_packaged"] =
                "tokenizer/model.spm";
            if (std::filesystem::exists(candidate_model_path)) {
                out_model_path = candidate_model_path;
            } else {
                package_config["effective"]["model_file_packaged"] = nullptr;
                package_config["effective"]["model_file_package_warning"] =
                    "Original model_file path did not exist at export time";
            }
        }

        out_config_json = package_config.dump(4);
        return true;
    } catch (const std::exception& e) {
        spdlog::warn("Could not infer text tokenizer assets from graph: {}",
                     e.what());
        return false;
    }
}

std::string ToLowerInvariant(const std::string& value) {
    std::string lowered = value;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return lowered;
}

bool ReadInt64Param(
    const nlohmann::json& params,
    const char* key,
    int64_t& out_value
) {
    if (!params.contains(key)) {
        return false;
    }

    const auto& value = params[key];
    if (value.is_number_integer()) {
        out_value = value.get<int64_t>();
        return true;
    }
    if (value.is_number_unsigned()) {
        out_value = static_cast<int64_t>(value.get<uint64_t>());
        return true;
    }
    if (value.is_number_float()) {
        out_value = static_cast<int64_t>(value.get<double>());
        return true;
    }
    if (value.is_string()) {
        try {
            out_value = std::stoll(value.get<std::string>());
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

bool ReadBoolParam(
    const nlohmann::json& params,
    const char* key,
    bool& out_value
) {
    if (!params.contains(key)) {
        return false;
    }

    const auto& value = params[key];
    if (value.is_boolean()) {
        out_value = value.get<bool>();
        return true;
    }
    if (value.is_number_integer()) {
        out_value = value.get<int64_t>() != 0;
        return true;
    }
    if (value.is_string()) {
        const auto lowered = ToLowerInvariant(value.get<std::string>());
        if (lowered == "true" || lowered == "1" || lowered == "yes" ||
            lowered == "on") {
            out_value = true;
            return true;
        }
        if (lowered == "false" || lowered == "0" || lowered == "off") {
            out_value = false;
            return true;
        }
    }
    return false;
}

bool InferSequenceAssetsFromGraph(
    const std::string& graph_json,
    InferredSequenceConfig& out_config
) {
    out_config = InferredSequenceConfig{};
    if (graph_json.empty()) {
        return false;
    }

    try {
        const auto graph = nlohmann::json::parse(graph_json);
        if (!graph.contains("nodes") || !graph["nodes"].is_array()) {
            return false;
        }

        const auto is_sequence_like_key = [](const std::string& key) {
            static const char* keys[] = {
                "token_column",
                "tokens_column",
                "token_sequence_column",
                "pos_column",
                "pos_sequence_column",
                "tag_column",
                "tags_column",
                "tag_sequence_column",
                "sentence_id_column",
                "sequence_id_column",
                "max_sequence_length",
                "sequence_length",
                "ignore_index",
                "target_ignore_index",
                "causal_lm_targets",
                "create_causal_lm_targets",
                "shifted_targets",
                "batch_layout",
                "attention_mask",
                "return_sequences",
                "sequence_payload",
                "tag_vocab_file",
                "vocab_file"
            };

            for (const char* known_key : keys) {
                if (key == known_key) {
                    return true;
                }
            }
            return false;
        };

        // The loss's ignore_index is the run's one value (RunIgnoreIndex,
        // TOFIX242 2.4f): it wins over a builder's or Data Loader's.
        std::optional<int64_t> loss_ignore_index;
        for (const auto& node : graph["nodes"]) {
            if (!node.contains("parameters") || !node["parameters"].is_object()) {
                continue;
            }

            const auto& params = node["parameters"];
            const auto type = static_cast<gui::NodeType>(node.value("type", -1));
            if (type == gui::NodeType::CrossEntropyLoss || type == gui::NodeType::NLLLoss ||
                type == gui::NodeType::PreferencePairLoss) {
                int64_t loss_ignore = 0;
                if (ReadInt64Param(params, "ignore_index", loss_ignore)) loss_ignore_index = loss_ignore;
            }
            const std::string node_name =
                node.contains("name") && node["name"].is_string()
                    ? node["name"].get<std::string>()
                    : "";
            const std::string node_name_lower = ToLowerInvariant(node_name);

            bool looks_sequence_like = false;
            for (const auto& param : params.items()) {
                if (is_sequence_like_key(param.key())) {
                    looks_sequence_like = true;
                    break;
                }
            }

            if (!looks_sequence_like) {
                // Keep this conservative: only promote to sequence assets if we
                // clearly see sequence semantics in parameters.
                const bool has_vocab_like = params.contains("vocab_file") ||
                                           params.contains("tag_vocab_file") ||
                                           params.contains("outside_tag") ||
                                           params.contains("pad_tag") ||
                                           params.contains("bio_scheme");
                if (!has_vocab_like) {
                    continue;
                }
                looks_sequence_like = has_vocab_like;
            }

            if (looks_sequence_like) {
                out_config.enabled = true;
            }

            if (params.contains("batch_layout")) {
                bool batch_first = true;
                if (ReadBoolParam(params, "batch_layout", batch_first)) {
                    out_config.batch_first = batch_first;
                } else {
                    const auto layout =
                        ToLowerInvariant(params["batch_layout"].get<std::string>());
                    out_config.batch_first = layout != "time_first";
                }
            }

            bool causal_lm_targets = out_config.create_causal_lm_targets;
            if (ReadBoolParam(params, "create_causal_lm_targets", causal_lm_targets) ||
                ReadBoolParam(params, "causal_lm_targets", causal_lm_targets) ||
                (params.contains("target_ids") && params["target_ids"].is_array()) ||
                (params.contains("shifted_targets") && params["shifted_targets"].is_array())) {
                out_config.create_causal_lm_targets = causal_lm_targets;
            }

            int64_t max_sequence_length = out_config.max_sequence_length;
            if (ReadInt64Param(params, "max_sequence_length", max_sequence_length) ||
                ReadInt64Param(params, "sequence_length", max_sequence_length)) {
                out_config.max_sequence_length =
                    max_sequence_length < 0 ? 0 : static_cast<size_t>(max_sequence_length);
            }

            int64_t tag_ignore_index = out_config.tag_ignore_index;
            if (ReadInt64Param(params, "ignore_index", tag_ignore_index)) {
                out_config.tag_ignore_index = tag_ignore_index;
            }

            int64_t target_ignore_index = out_config.target_ignore_index;
            if (ReadInt64Param(params, "target_ignore_index", target_ignore_index)) {
                out_config.target_ignore_index = target_ignore_index;
            }

            int64_t token_pad_id = out_config.word_pad_id;
            if (ReadInt64Param(params, "token_pad_value", token_pad_id)) {
                out_config.word_pad_id = token_pad_id;
            }
            int64_t pos_pad_id = out_config.pos_pad_id;
            if (ReadInt64Param(params, "pos_pad_value", pos_pad_id)) {
                out_config.pos_pad_id = pos_pad_id;
            }

            auto infer_vocab_for_node = [&]() {
                auto resolve_path = [&](const nlohmann::json& path_value) {
                    if (!path_value.is_string()) {
                        return std::string{};
                    }
                    const auto path = path_value.get<std::string>();
                    return path;
                };

                if (params.contains("tag_vocab_file")) {
                    const auto tag_path = resolve_path(params["tag_vocab_file"]);
                    if (!tag_path.empty()) {
                        out_config.tag_vocab_path = tag_path;
                    }
                    return;
                }

                if (!params.contains("vocab_file")) {
                    return;
                }

                const auto vocab_path = resolve_path(params["vocab_file"]);
                if (vocab_path.empty()) {
                    return;
                }

                const bool tag_like = params.contains("outside_tag") ||
                                      params.contains("pad_tag") ||
                                      params.contains("bio_scheme") ||
                                      (node_name_lower.find("tag") != std::string::npos);
                const bool pos_like = params.contains("pad_tag") == false &&
                                     !tag_like &&
                                     (node_name_lower.find("pos") != std::string::npos);

                if (tag_like) {
                    out_config.tag_vocab_path = vocab_path;
                } else if (pos_like) {
                    out_config.pos_vocab_path = vocab_path;
                } else {
                    out_config.token_vocab_path = vocab_path;
                }
            };
            infer_vocab_for_node();
        }
        if (loss_ignore_index) {
            out_config.tag_ignore_index = *loss_ignore_index;
            out_config.target_ignore_index = *loss_ignore_index;
        }

        return out_config.enabled;
    } catch (const std::exception&) {
        spdlog::warn("Could not infer sequence assets from graph");
        out_config = InferredSequenceConfig{};
        return false;
    }
}

std::string ReadStringParam(const nlohmann::json& params, const char* key) {
    if (!params.contains(key)) {
        return {};
    }
    const auto& value = params[key];
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (value.is_number_integer()) {
        return std::to_string(value.get<int64_t>());
    }
    if (value.is_number_unsigned()) {
        return std::to_string(value.get<uint64_t>());
    }
    return {};
}

bool ReadTruthyParam(const nlohmann::json& params, const char* key) {
    bool bool_value = false;
    if (ReadBoolParam(params, key, bool_value)) {
        return bool_value;
    }
    const std::string value = ToLowerInvariant(ReadStringParam(params, key));
    return value == "required" || value == "present";
}

bool HasNonEmptyParam(const nlohmann::json& params, const char* key) {
    return params.contains(key) && !ReadStringParam(params, key).empty();
}

bool DeclaresBertEncoderFamily(const nlohmann::json& node,
                               const nlohmann::json& params) {
    const std::string node_name =
        node.contains("name") && node["name"].is_string()
            ? ToLowerInvariant(node["name"].get<std::string>())
            : "";
    if (node_name.find("bert") != std::string::npos) {
        return true;
    }

    static const char* family_keys[] = {
        "model_family", "encoder_family", "text_model_family"
    };
    for (const char* key : family_keys) {
        const std::string value = ToLowerInvariant(ReadStringParam(params, key));
        if (value == "bert" || value == "bert_encoder" ||
            value == "bert-style" || value == "bert_style") {
            return true;
        }
    }

    return ReadTruthyParam(params, "bert_style") ||
           ReadTruthyParam(params, "bert_encoder");
}

bool DeclaresBertAttentionMask(const nlohmann::json& params) {
    return ReadTruthyParam(params, "attention_mask") ||
           HasNonEmptyParam(params, "attention_mask_column");
}

bool DeclaresBertTokenTypeIds(const nlohmann::json& params) {
    if (ReadTruthyParam(params, "token_type_ids") ||
        ReadTruthyParam(params, "segment_ids") ||
        ReadTruthyParam(params, "use_token_type_ids") ||
        ReadTruthyParam(params, "use_segment_ids")) {
        return true;
    }

    static const char* keys[] = {
        "token_type_column", "token_type_ids_column", "segment_column",
        "segment_ids_column", "segment_vocab_file", "token_type_vocab_file",
        "type_vocab_size"
    };
    for (const char* key : keys) {
        if (HasNonEmptyParam(params, key)) {
            return true;
        }
    }
    return false;
}

std::vector<int> ReadIntListParam(const nlohmann::json& params,
                                  const char* key) {
    std::vector<int> result;
    if (!params.contains(key)) {
        return result;
    }
    const auto& value = params[key];
    if (value.is_array()) {
        for (const auto& item : value) {
            if (item.is_number_integer()) {
                result.push_back(item.get<int>());
            } else if (item.is_string()) {
                try {
                    result.push_back(std::stoi(item.get<std::string>()));
                } catch (...) {
                    return {};
                }
            }
        }
        return result;
    }

    std::string text = ReadStringParam(params, key);
    text.erase(std::remove(text.begin(), text.end(), '['), text.end());
    text.erase(std::remove(text.begin(), text.end(), ']'), text.end());
    text.erase(std::remove(text.begin(), text.end(), ' '), text.end());
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (token.empty()) {
            continue;
        }
        try {
            result.push_back(std::stoi(token));
        } catch (...) {
            return {};
        }
    }
    return result;
}

bool SelectsClsToken(const nlohmann::json& params) {
    int64_t dim = 0;
    if (ReadInt64Param(params, "dim", dim) && dim != 0) {
        return false;
    }
    const auto indices = ReadIntListParam(params, "indices");
    return indices.size() == 1 && indices.front() == 0;
}

bool PoolsSequence(const nlohmann::json& params) {
    int64_t dim = -1;
    return ReadInt64Param(params, "dim", dim) && dim == 0;
}

bool InferBertEncoderConfigFromGraph(
    const std::string& graph_json,
    InferredBertEncoderConfig& out_config
) {
    out_config = InferredBertEncoderConfig{};
    if (graph_json.empty()) {
        return false;
    }

    try {
        const auto graph = nlohmann::json::parse(graph_json);
        if (!graph.contains("nodes") || !graph["nodes"].is_array()) {
            return false;
        }

        bool declared_bert = false;
        bool has_token_embedding = false;
        bool has_positional_encoding = false;
        bool has_encoder_stack = false;
        bool has_cls_extraction = false;
        bool has_sequence_pooling = false;
        bool has_dense_head = false;
        bool has_time_distributed_head = false;
        bool has_sequence_tag_output = false;

        for (const auto& node : graph["nodes"]) {
            const nlohmann::json empty_params = nlohmann::json::object();
            const auto& params =
                node.contains("parameters") && node["parameters"].is_object()
                    ? node["parameters"]
                    : empty_params;
            declared_bert = declared_bert ||
                            DeclaresBertEncoderFamily(node, params);
            out_config.has_attention_mask =
                out_config.has_attention_mask ||
                DeclaresBertAttentionMask(params);
            out_config.requires_token_type_ids =
                out_config.requires_token_type_ids ||
                DeclaresBertTokenTypeIds(params);

            const auto type = static_cast<gui::NodeType>(
                node.value("type", static_cast<int>(gui::NodeType::DataInput)));
            switch (type) {
                case gui::NodeType::Embedding:
                    has_token_embedding = true;
                    break;
                case gui::NodeType::PositionalEncoding:
                    has_positional_encoding = true;
                    break;
                case gui::NodeType::TransformerEncoder:
                    has_encoder_stack = true;
                    break;
                case gui::NodeType::TensorIndexSelect:
                    has_cls_extraction = has_cls_extraction ||
                                         SelectsClsToken(params);
                    break;
                case gui::NodeType::TensorMean:
                case gui::NodeType::TensorMax:
                    has_sequence_pooling = has_sequence_pooling ||
                                           PoolsSequence(params);
                    break;
                case gui::NodeType::Dense:
                    has_dense_head = true;
                    break;
                case gui::NodeType::TimeDistributed:
                    has_time_distributed_head = true;
                    break;
                case gui::NodeType::SequenceTagOutput:
                    has_sequence_tag_output = true;
                    break;
                default:
                    break;
            }
        }

        out_config.detected =
            declared_bert ||
            (has_encoder_stack &&
             (has_time_distributed_head || has_sequence_tag_output ||
              has_cls_extraction || has_sequence_pooling));
        if (!out_config.detected) {
            return false;
        }

        out_config.input_kind = has_token_embedding ? "token_ids"
                                                    : "encoded_tensor";
        if (has_sequence_tag_output || has_time_distributed_head) {
            out_config.task = "token_classification";
            out_config.output_contract = "Float32[batch,seq,classes]";
            out_config.supported = has_encoder_stack &&
                                   has_time_distributed_head &&
                                   !out_config.requires_token_type_ids;
        } else {
            out_config.task = "sequence_classification";
            out_config.output_contract = "Float32[batch,classes]";
            out_config.supported = has_encoder_stack && has_dense_head &&
                                   (has_cls_extraction || has_sequence_pooling) &&
                                   !out_config.requires_token_type_ids;
        }

        if (out_config.input_kind == "token_ids" &&
            !has_positional_encoding) {
            out_config.supported = false;
        }
        return true;
    } catch (const std::exception&) {
        spdlog::warn("Could not infer BERT encoder metadata from graph");
        out_config = InferredBertEncoderConfig{};
        return false;
    }
}
} // namespace

namespace {
// The extension node types a graph uses, once each, from its nodes'
// extension blocks (TOFIX125 P6). Empty for a graph without any.
std::vector<ModelExtensionRequirement> ExtensionRequirementsFromGraph(const std::string& graph_json) {
    std::vector<ModelExtensionRequirement> out;
    if (graph_json.empty()) return out;
    const auto graph = nlohmann::json::parse(graph_json, nullptr, false);
    if (graph.is_discarded() || !graph.contains("nodes") || !graph["nodes"].is_array()) return out;
    for (const auto& node : graph["nodes"]) {
        if (!node.is_object() || !node.contains("extension") || !node["extension"].is_object()) continue;
        const auto& block = node["extension"];
        ModelExtensionRequirement requirement{block.value("type_id", ""), block.value("version", ""),
                                              block.value("content_hash", "")};
        if (requirement.type_id.empty()) continue;
        const bool known = std::any_of(out.begin(), out.end(), [&](const auto& item) {
            return item.type_id == requirement.type_id;
        });
        if (!known) out.push_back(std::move(requirement));
    }
    return out;
}
}  // namespace

ExportResult ModelExporter::Export(
    IExecutableModel& model,
    const Optimizer* optimizer,
    const TrainingMetrics* training_metrics,
    const std::string& graph_json,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    auto start_time = std::chrono::steady_clock::now();

    // Determine format from options or path
    ModelFormat format = options.format;
    if (format == ModelFormat::Unknown) {
        format = DetectFormat(output_path);
    }

    ExportResult result;
    // ONNX and GGUF are written from a layer stack.
    SequentialModel* stack = model.AsSequentialModel();
    if (!stack && (format == ModelFormat::ONNX || format == ModelFormat::GGUF)) {
        result.success = false;
        result.error_message = errors::FormatError(
            errors::Serialization::ExportFormatUnavailable,
            "A graph with branches exports to a CyxWiz package (.cyxmodel) or Safetensors, not this format yet");
        last_error_ = result.error_message;
        return result;
    }

    switch (format) {
        case ModelFormat::CyxModel:
            result = ExportCyxModel(model, optimizer, training_metrics,
                                    graph_json, output_path, options, progress_cb);
            break;

        case ModelFormat::ONNX:
            result = ExportONNX(*stack, output_path, options, progress_cb);
            break;

        case ModelFormat::Safetensors:
            result = ExportSafetensors(model, output_path, options, progress_cb);
            break;

        case ModelFormat::GGUF:
            result = ExportGGUF(*stack, output_path, options, progress_cb);
            break;

        default:
            result.success = false;
            result.error_message = errors::FormatError(
                errors::Serialization::ExportFormatUnavailable,
                "Unknown or unsupported export format");
            return result;
    }

    auto end_time = std::chrono::steady_clock::now();
    result.export_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count();

    return result;
}

ExportResult ModelExporter::ExportCyxModel(
    SequentialModel& model,
    const Optimizer* optimizer,
    const TrainingMetrics* training_metrics,
    const std::string& graph_json,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    return WriteCyxModel(model.GetParameters(), model.Size(), true, optimizer, training_metrics, graph_json,
                         output_path, options, progress_cb);
}

ExportResult ModelExporter::ExportCyxModel(
    IExecutableModel& model,
    const Optimizer* optimizer,
    const TrainingMetrics* training_metrics,
    const std::string& graph_json,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    return WriteCyxModel(model.GetParameters(), model.LayerCount(), model.AsSequentialModel() != nullptr,
                         optimizer, training_metrics, graph_json, output_path, options, progress_cb);
}

ExportResult ModelExporter::WriteCyxModel(
    const std::map<std::string, Tensor>& params,
    size_t layer_count,
    bool layer_stack,
    const Optimizer* optimizer,
    const TrainingMetrics* training_metrics,
    const std::string& source_graph_json,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    ExportResult result;
    result.output_path = output_path;

    if (progress_cb) progress_cb(0, 6, "Preparing model data...");

    try {
        const std::string graph_json = WithCountedClasses(source_graph_json, options.counted_classes);
        ExportOptions resolved_options = options;
        if (resolved_options.include_tokenizer_assets &&
            resolved_options.text_tokenizer_vocab_data.empty() &&
            resolved_options.text_tokenizer_model_data.empty() &&
            resolved_options.text_tokenizer_config_json.empty()) {
            std::string inferred_config;
            std::string inferred_vocab_path;
            std::string inferred_model_path;
            if (InferTextTokenizerAssetsFromGraph(graph_json,
                                                  inferred_config,
                                                  inferred_vocab_path,
                                                  inferred_model_path)) {
                resolved_options.text_tokenizer_config_json =
                    std::move(inferred_config);
                if (resolved_options.text_tokenizer_vocab_path.empty()) {
                    resolved_options.text_tokenizer_vocab_path =
                        std::move(inferred_vocab_path);
                }
                if (resolved_options.text_tokenizer_model_path.empty()) {
                    resolved_options.text_tokenizer_model_path =
                        std::move(inferred_model_path);
                }
            }
        }

        InferredSequenceConfig inferred_sequence_config;
        if (resolved_options.include_sequence_assets && resolved_options.text_tokenizer_vocab_data.empty() &&
            InferSequenceAssetsFromGraph(graph_json, inferred_sequence_config)) {
            if (resolved_options.sequence_token_vocabulary_path.empty() &&
                !inferred_sequence_config.token_vocab_path.empty()) {
                resolved_options.sequence_token_vocabulary_path =
                    inferred_sequence_config.token_vocab_path;
            }
            if (resolved_options.sequence_pos_vocabulary_path.empty() &&
                !inferred_sequence_config.pos_vocab_path.empty()) {
                resolved_options.sequence_pos_vocabulary_path =
                    inferred_sequence_config.pos_vocab_path;
            }
            if (resolved_options.sequence_tag_vocabulary_path.empty() &&
                !inferred_sequence_config.tag_vocab_path.empty()) {
                resolved_options.sequence_tag_vocabulary_path =
                    inferred_sequence_config.tag_vocab_path;
            }

            resolved_options.sequence_max_sequence_length =
                inferred_sequence_config.max_sequence_length != 0
                    ? inferred_sequence_config.max_sequence_length
                    : resolved_options.sequence_max_sequence_length;
            resolved_options.sequence_batch_first =
                inferred_sequence_config.batch_first;
            resolved_options.sequence_create_causal_lm_targets =
                inferred_sequence_config.create_causal_lm_targets;
            resolved_options.sequence_word_pad_id =
                inferred_sequence_config.word_pad_id;
            resolved_options.sequence_pos_pad_id =
                inferred_sequence_config.pos_pad_id;
            resolved_options.sequence_tag_ignore_index =
                inferred_sequence_config.tag_ignore_index;
            resolved_options.sequence_target_ignore_index =
                inferred_sequence_config.target_ignore_index;
        }

        InferredBertEncoderConfig inferred_bert_config;
        const bool has_bert_encoder_config =
            InferBertEncoderConfigFromGraph(graph_json, inferred_bert_config);

        // 1. Create manifest
        ModelManifest manifest = CreateManifest(layer_count, layer_stack, training_metrics,
                                                resolved_options);
        if (resolved_options.sequence_create_causal_lm_targets) {
            manifest.model_family = "causal_lm";
            manifest.supports_generation = true;
            manifest.generation_output_contract = "Float32[1,seq,vocab]";
        }
        if (has_bert_encoder_config && inferred_bert_config.supported &&
            !resolved_options.sequence_create_causal_lm_targets) {
            manifest.model_family = "bert_encoder";
            manifest.supports_bert_encoder = true;
            manifest.bert_encoder_task = inferred_bert_config.task;
            manifest.bert_encoder_input_kind = inferred_bert_config.input_kind;
            manifest.bert_encoder_output_contract =
                inferred_bert_config.output_contract;
            manifest.bert_encoder_has_attention_mask =
                inferred_bert_config.has_attention_mask;
            manifest.bert_encoder_requires_token_type_ids =
                inferred_bert_config.requires_token_type_ids;
        }
        manifest.has_tokenizer = resolved_options.include_tokenizer_assets &&
            !resolved_options.text_tokenizer_config_json.empty();
        manifest.has_vocabulary = resolved_options.include_tokenizer_assets &&
            (!resolved_options.text_tokenizer_vocab_path.empty() || !resolved_options.text_tokenizer_vocab_data.empty());
        manifest.has_tree_model_artifact =
            resolved_options.include_tree_model_artifact;
        if (manifest.has_tree_model_artifact) {
            if (!resolved_options.tree_model_artifact_json.empty()) {
                try {
                    const auto artifact_json =
                        nlohmann::json::parse(
                            resolved_options.tree_model_artifact_json);
                    manifest.tree_model_type =
                        artifact_json.value("model_type", "");
                } catch (const std::exception&) {
                    manifest.tree_model_type.clear();
                }
            } else if (!resolved_options.tree_model_artifact_path.empty()) {
                manifest.tree_model_type = ReadTreeModelArtifactType(
                    resolved_options.tree_model_artifact_path);
            }
        }
        if (resolved_options.include_sequence_assets) {
            manifest.has_sequence =
                inferred_sequence_config.enabled ||
                !resolved_options.sequence_token_vocabulary_path.empty() ||
                !resolved_options.sequence_pos_vocabulary_path.empty() ||
                !resolved_options.sequence_tag_vocabulary_path.empty() ||
                resolved_options.sequence_max_sequence_length != 0;
            manifest.has_sequence_token_vocabulary =
                !resolved_options.sequence_token_vocabulary_path.empty();
            manifest.has_sequence_pos_vocabulary =
                !resolved_options.sequence_pos_vocabulary_path.empty();
            manifest.has_sequence_tag_vocabulary =
                !resolved_options.sequence_tag_vocabulary_path.empty();
            manifest.sequence_batch_first =
                resolved_options.sequence_batch_first;
            manifest.sequence_create_causal_lm_targets =
                resolved_options.sequence_create_causal_lm_targets;
            manifest.sequence_max_sequence_length =
                resolved_options.sequence_max_sequence_length;
            manifest.sequence_word_pad_id =
                resolved_options.sequence_word_pad_id;
            manifest.sequence_pos_pad_id =
                resolved_options.sequence_pos_pad_id;
            manifest.sequence_tag_ignore_index =
                resolved_options.sequence_tag_ignore_index;
            manifest.sequence_target_ignore_index =
                resolved_options.sequence_target_ignore_index;
            manifest.sequence_token_vocabulary_path =
                manifest.has_sequence_token_vocabulary ? "sequence/token_vocab.txt" : "";
            manifest.sequence_pos_vocabulary_path =
                manifest.has_sequence_pos_vocabulary ? "sequence/pos_vocab.txt" : "";
            manifest.sequence_tag_vocabulary_path =
                manifest.has_sequence_tag_vocabulary ? "sequence/tag_vocab.txt" : "";
        }
        // The lengths contract (TrainingExportMetadata): the pad id of the
        // token rows and, per module that can take lengths, whether it reads
        // them; the server pairs it with the model it rebuilds.
        manifest.token_pad_id = resolved_options.token_pad_id;
        manifest.sequence_length_readers = resolved_options.sequence_length_readers;
        if (manifest.has_tree_model_artifact) {
            manifest.tree_model_artifact_path = "tree/model.json";
        }

        if (progress_cb) progress_cb(1, 6, "Extracting weights...");

        // 2. Extract weights from model
        std::map<std::string, std::vector<uint8_t>> weights;
        std::map<std::string, std::vector<int64_t>> weight_shapes;
        std::map<std::string, TensorDType> weight_dtypes;

        for (const auto& [name, tensor] : params) {
            const size_t bytes = CountExportTensor(result, tensor);
            weight_shapes[name] = GetTensorShape(tensor);
            weights[name] = TensorToBytes(tensor, bytes);
            switch(tensor.GetDataType()) {
                case DataType::Float32: weight_dtypes[name]=TensorDType::Float32; break;
                case DataType::Float64: weight_dtypes[name]=TensorDType::Float64; break;
                case DataType::Int32: weight_dtypes[name]=TensorDType::Int32; break;
                case DataType::Int64: weight_dtypes[name]=TensorDType::Int64; break;
                case DataType::UInt8: weight_dtypes[name]=TensorDType::UInt8; break;
                default: throw std::runtime_error("Unsupported native export dtype: "+name);
            }
        }

        result.num_layers = manifest.num_layers;
        manifest.num_parameters = result.num_parameters;

        if (progress_cb) progress_cb(2, 6, "Creating training config...");

        // 3. Create training config
        TrainingConfig config = resolved_options.trained_config
            ? *resolved_options.trained_config : CreateTrainingConfig(optimizer, training_metrics);
        if (training_metrics) config.epochs = training_metrics->last_executed_epoch > 0
            ? training_metrics->last_executed_epoch : training_metrics->current_epoch;

        if (progress_cb) progress_cb(3, 6, "Creating training history...");

        // 4. Create training history
        TrainingHistory* history_ptr = nullptr;
        TrainingHistory history;
        if (options.include_training_history && training_metrics) {
            history = CreateTrainingHistory(training_metrics);
            history_ptr = &history;
            manifest.has_training_history = true;
        }

        if (progress_cb) progress_cb(4, 6, "Extracting optimizer state...");

        // 5. Extract optimizer state (if requested)
        // Note: Optimizer state export requires adding GetState() to Optimizer interface
        // For now, we store basic optimizer info in the config
        std::map<std::string, std::vector<uint8_t>>* optimizer_state_ptr = nullptr;
        if (options.include_optimizer_state && optimizer) {
            // TODO: Implement optimizer state export when Optimizer::GetState() is added
            // For now, optimizer state is not exported but config contains optimizer type/lr
            manifest.has_optimizer_state = false;
        }

        // Update manifest flags
        manifest.has_graph = options.include_graph && !graph_json.empty();
        manifest.extensions = ExtensionRequirementsFromGraph(graph_json);
        // An extension node is rebuilt through its extension from the
        // graph's extension block: without the graph it cannot be placed
        // (TOFIX125 P6).
        if (!manifest.extensions.empty() && !manifest.has_graph) {
            result.success = false;
            result.error_message = errors::FormatError(
                errors::Serialization::ModelSaveFailed,
                "A model with extension nodes needs its graph in the package (Include: Graph)");
            last_error_ = result.error_message;
            return result;
        }
        // A graph model is rebuilt from its graph: without it the weights
        // cannot be placed.
        if (!layer_stack && !manifest.has_graph) {
            result.success = false;
            result.error_message = errors::FormatError(
                errors::Serialization::ModelSaveFailed,
                "A graph with branches needs its graph in the package (Include: Graph)");
            last_error_ = result.error_message;
            return result;
        }

        if (progress_cb) progress_cb(5, 6, "Writing .cyxmodel file...");

        // 6. Create the .cyxmodel archive
        formats::CyxModelFormat cyxmodel;
        bool success = cyxmodel.Create(
            output_path,
            manifest,
            resolved_options.include_graph ? graph_json : "",
            config,
            history_ptr,
            weights,
            weight_shapes,
            optimizer_state_ptr,
            resolved_options,
            &weight_dtypes
        );

        if (!success) {
            result.success = false;
            result.error_message = errors::FormatError(
                errors::Serialization::ModelSaveFailed,
                cyxmodel.GetLastError());
            last_error_ = result.error_message;
            return result;
        }

        if (progress_cb) progress_cb(6, 6, "Export complete!");

        // Get file size
        if (std::filesystem::exists(output_path)) {
            if (std::filesystem::is_directory(output_path)) {
                // Directory-based format - sum up all files
                size_t total_size = 0;
                for (const auto& entry : std::filesystem::recursive_directory_iterator(output_path)) {
                    if (entry.is_regular_file()) {
                        total_size += entry.file_size();
                    }
                }
                result.file_size_bytes = total_size;
            } else {
                result.file_size_bytes = std::filesystem::file_size(output_path);
            }
        }

        result.success = true;
        spdlog::info("Exported model to {} ({} parameters, {} layers, {} bytes)",
                     output_path, result.num_parameters, result.num_layers, result.file_size_bytes);

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = errors::FormatError(
            errors::Serialization::ModelSaveFailed,
            "Export failed",
            e.what());
        last_error_ = result.error_message;
        spdlog::error("Model export failed: {}", e.what());
    }

    return result;
}

#ifdef CYXWIZ_HAS_ONNX_EXPORT
namespace {

void OnnxInt(onnx::NodeProto* node, const char* name, int64_t value) {
    auto* attr = node->add_attribute();
    attr->set_name(name);
    attr->set_type(onnx::AttributeProto::INT);
    attr->set_i(value);
}

void OnnxFloat(onnx::NodeProto* node, const char* name, float value) {
    if (!std::isfinite(value)) throw std::invalid_argument(node->name() + " needs a finite " + name);
    auto* attr = node->add_attribute();
    attr->set_name(name);
    attr->set_type(onnx::AttributeProto::FLOAT);
    attr->set_f(value);
}

void OnnxBatch(onnx::ValueInfoProto* value, const char* name, const std::vector<int64_t>& sample) {
    value->set_name(name);
    auto* type = value->mutable_type()->mutable_tensor_type();
    type->set_elem_type(onnx::TensorProto::FLOAT);
    auto* shape = type->mutable_shape();
    shape->add_dim()->set_dim_param("batch_size");
    for (int64_t dim : sample) shape->add_dim()->set_dim_value(dim);
}

// Inference over a dense stack. Walk the modules, including those with no
// weights. A parameter name never determines the operator or its position.
// Validation uses the same walk without reading any device buffers.
void BuildOnnxStack(onnx::ModelProto& proto, SequentialModel& model, const ExportOptions& options,
                    ExportResult& result, bool write_weights) {
    const int opset = options.onnx_opset_version;
    if (opset < 7 || opset > 20) throw std::invalid_argument("ONNX dense export supports opsets 7 through 20");
    if (options.quantization != Quantization::None)
        throw std::invalid_argument("ONNX dense export supports unquantized Float32 weights only");
    for (const auto& axis : options.dynamic_axes)
        if (axis != "input:0" && axis != "output:0")
            throw std::invalid_argument("Only the ONNX batch axis is dynamic: " + axis);

    proto.set_ir_version(opset >= 19 ? 9 : 8);
    proto.set_producer_name("CyxWiz Engine");
    proto.set_producer_version("0.2.0");
    proto.set_domain("ai.cyxwiz");
    proto.set_model_version(1);
    proto.add_opset_import()->set_version(opset);
    auto* graph = proto.mutable_graph();
    graph->set_name(options.model_name.empty() ? "cyxwiz_model" : options.model_name);
    result.num_layers = ExportLayerCount(model.Size());

    // A trained sample has no batch axis. With no saved input shape, the
    // first Linear supplies the width and the caller passes rows.
    std::vector<int64_t> input;
    if (options.trained_config) input = options.trained_config->input_shape;
    if (input.size() >= static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("ONNX input rank exceeds the supported range");
    int rank = input.empty() ? 2 : 1 + static_cast<int>(input.size());
    uint64_t width = input.empty() ? 0 : 1;
    for (int64_t dim : input) {
        if (dim <= 0) throw std::invalid_argument("ONNX input dimensions must be positive");
        width = CheckedParameterProduct(width, static_cast<uint64_t>(dim));
    }

    std::string current = "input";
    const auto make_node = [&](const char* op) {
        if (graph->node_size() == (std::numeric_limits<int>::max)())
            throw std::overflow_error("Too many ONNX nodes");
        auto* node = graph->add_node();
        node->set_op_type(op);
        node->set_name(std::string(op) + "_" + std::to_string(graph->node_size()));
        node->add_output(node->name() + "_out");
        return node;
    };
    const auto emit = [&](const char* op) {
        auto* node = make_node(op);
        node->add_input(current);
        current = node->output(0);
        return node;
    };
    const auto parameter = [&](onnx::NodeProto* node, const std::string& name, const Tensor& tensor,
                               std::span<const int> affine_shape = {}) {
        if (tensor.GetDataType() != DataType::Float32)
            throw std::invalid_argument(name + " must be Float32 for ONNX dense export");
        const size_t bytes = CountExportTensor(result, tensor);
        if (result.total_tensor_bytes > static_cast<size_t>((std::numeric_limits<int>::max)()))
            throw std::overflow_error("ONNX weights exceed the single protobuf size limit");
        node->add_input(name);
        auto* init = graph->add_initializer();
        init->set_name(name);
        init->set_data_type(onnx::TensorProto::FLOAT);
        if (affine_shape.empty()) {
            for (size_t dim : tensor.Shape()) init->add_dims(ExportDimension(dim));
        } else {
            // Native LayerNorm stores the trailing axes in one row-major vector.
            for (int dim : affine_shape) init->add_dims(dim);
        }
        if (write_weights) init->set_raw_data(tensor.ReadData(), bytes);
    };

    bool has_linear = false;
    bool final_feature_softmax = false;
    for (size_t i = 0; i < model.Size(); ++i) {
        auto* module = model.GetModule(i);
        const std::string prefix = "layer" + std::to_string(i) + ".";
        if (!module) throw std::invalid_argument(prefix + "missing module");
        const auto& type = typeid(*module);
        if (type == typeid(DropoutModule)) {
            // Evaluation is an identity. Do not change the live model's training flag.
            emit("Identity");
            continue;
        }
        // Flatten on dense rows preserves the feature distribution.
        final_feature_softmax = final_feature_softmax && type == typeid(FlattenModule) && rank == 2;
        if (type == typeid(LinearModule)) {
            // GetParameters copies host-backed tensors. Keep only this layer's
            // copy alive and give the initializer the native [out,in] layout.
            const auto params = module->GetParameters();
            const auto& weight = params.at("weight");
            const auto& shape = weight.Shape();
            if (rank != 2 || shape.size() != 2 || !shape[0] || !shape[1] || (width && width != shape[1]))
                throw std::invalid_argument(prefix + "Linear needs [batch, in_features] matching its weight");
            if (input.empty()) input.push_back(ExportDimension(shape[1]));
            width = shape[0];
            auto* node = emit("Gemm");
            OnnxInt(node, "transB", 1);
            parameter(node, prefix + "weight", weight);
            if (auto bias = params.find("bias"); bias != params.end()) {
                const auto& dims = bias->second.Shape();
                if (dims.size() != 1 || dims.front() != width)
                    throw std::invalid_argument(prefix + "bias must have shape [out_features]");
                parameter(node, prefix + "bias", bias->second);
            } else if (opset < 11) {
                throw std::invalid_argument(prefix + "Linear without bias requires ONNX opset 11 or later");
            }
            has_linear = true;
        } else if (type == typeid(LayerNormModule)) {
            if (opset < 17) throw std::invalid_argument(prefix + "LayerNorm requires ONNX opset 17 or later");
            const auto& norm = *static_cast<LayerNormModule*>(module);
            const auto& dims = norm.NormalizedShape();
            if (dims.empty() || dims.size() >= static_cast<size_t>(rank))
                throw std::invalid_argument(prefix + "LayerNorm must normalize trailing sample axes only");
            uint64_t elements = 1;
            for (int dim : dims) {
                if (dim <= 0) throw std::invalid_argument(prefix + "LayerNorm requires positive dimensions");
                elements = CheckedParameterProduct(elements, static_cast<uint64_t>(dim));
            }
            if (elements > (std::numeric_limits<size_t>::max)() / sizeof(float))
                throw std::overflow_error(prefix + "LayerNorm byte count exceeds the export limit");
            // Before Flatten the original axes still apply. After Flatten or
            // Linear we must use the current width, even if a saved shape exists.
            if (rank == 2) {
                if (width && width != elements)
                    throw std::invalid_argument(prefix + "LayerNorm normalized shape does not match the row width");
                width = elements;
            } else if (!std::equal(dims.rbegin(), dims.rend(), input.rbegin())) {
                throw std::invalid_argument(prefix + "LayerNorm normalized shape does not match the input suffix");
            }

            // ONNX requires Scale even for non-affine normalization. Generate
            // ones from the shape without fabricating learned weights or copying
            // a feature-sized constant into every export. Bias defaults to zero.
            std::string unit_scale;
            if (!norm.HasParameters()) {
                auto* shape = make_node("Constant");
                auto* axes = shape->add_attribute();
                axes->set_name("value_ints");
                axes->set_type(onnx::AttributeProto::INTS);
                for (int dim : dims) axes->add_ints(dim);
                auto* ones = make_node("ConstantOfShape");
                ones->add_input(shape->output(0));
                auto* value = ones->add_attribute();
                value->set_name("value");
                value->set_type(onnx::AttributeProto::TENSOR);
                auto* one = value->mutable_t();
                one->set_data_type(onnx::TensorProto::FLOAT);
                one->add_dims(1);
                one->add_float_data(1.0f);
                unit_scale = ones->output(0);
            }
            auto* node = emit("LayerNormalization");
            OnnxInt(node, "axis", -static_cast<int64_t>(dims.size()));
            OnnxFloat(node, "epsilon", norm.Epsilon());
            if (norm.HasParameters()) {
                const auto params = module->GetParameters();
                for (const char* field : {"gamma", "beta"}) {
                    const auto it = params.find(field);
                    if (it == params.end() || it->second.Shape().size() != 1 || it->second.Shape()[0] != elements)
                        throw std::invalid_argument(prefix + "LayerNorm " + field + " must match the normalized shape");
                    parameter(node, prefix + field, it->second, dims);
                }
            } else {
                node->add_input(unit_scale);
            }
        } else if (type == typeid(FlattenModule)) {
            const int start = static_cast<FlattenModule*>(module)->StartDim();
            if ((start < 0 ? start + rank : start) != 1)
                throw std::invalid_argument(prefix + "Flatten must preserve the batch and flatten all sample axes");
            OnnxInt(emit("Flatten"), "axis", 1);
            rank = 2;
        } else if (type == typeid(SoftmaxModule)) {
            const int dim = static_cast<SoftmaxModule*>(module)->Dim();
            const int axis = dim < 0 ? dim + rank : dim;
            if (axis < 0 || axis >= rank) throw std::invalid_argument(prefix + "Softmax axis out of range");
            // Before opset 13 Softmax flattens the selected axis and all that follow.
            if (opset < 13 && axis != rank - 1)
                throw std::invalid_argument(prefix + "Softmax on a non-final axis requires ONNX opset 13 or later");
            OnnxInt(emit("Softmax"), "axis", axis);
            final_feature_softmax = axis == rank - 1;
        } else if (type == typeid(ReLUModule)) {
            emit("Relu");
        } else if (type == typeid(SigmoidModule)) {
            emit("Sigmoid");
        } else if (type == typeid(TanhModule)) {
            emit("Tanh");
        } else if (type == typeid(LeakyReLUModule)) {
            OnnxFloat(emit("LeakyRelu"), "alpha", static_cast<LeakyReLUModule*>(module)->NegativeSlope());
        } else if (type == typeid(ELUModule)) {
            OnnxFloat(emit("Elu"), "alpha", static_cast<ELUModule*>(module)->Alpha());
        } else if (type == typeid(SELUModule)) {
            auto* node = emit("Selu");
            OnnxFloat(node, "alpha", SELUActivation::ALPHA);
            OnnxFloat(node, "gamma", SELUActivation::SCALE);
        } else if (type == typeid(PReLUModule)) {
            const auto params = module->GetParameters();
            const auto& alpha = params.at("alpha");
            const auto& dims = alpha.Shape();
            if (rank != 2 || dims.size() != 1 || (dims[0] != 1 && (!width || dims[0] != width)))
                throw std::invalid_argument(prefix + "PReLU requires a scalar or one slope per dense feature");
            parameter(emit("PRelu"), prefix + "alpha", alpha);
        } else if (type == typeid(SwishModule) || type == typeid(MishModule)) {
            const auto x = current;
            if (type == typeid(SwishModule)) emit("Sigmoid");
            else {
                emit("Softplus");
                emit("Tanh");
            }
            emit("Mul")->add_input(x);
        } else if (type == typeid(HardsigmoidModule) || type == typeid(HardswishModule)) {
            const auto x = current;
            auto* node = emit("HardSigmoid");
            OnnxFloat(node, "alpha", 1.0f / 6.0f);
            OnnxFloat(node, "beta", 0.5f);
            if (type == typeid(HardswishModule)) emit("Mul")->add_input(x);
        } else if (type == typeid(GELUModule) && opset >= 20) {
            auto* approx = emit("Gelu")->add_attribute();
            approx->set_name("approximate");
            approx->set_type(onnx::AttributeProto::STRING);
            approx->set_s("tanh");
        } else {
            throw std::invalid_argument(prefix + module->GetName() + " is unsupported by ONNX dense export at opset " +
                                        std::to_string(opset));
        }
    }

    if (!has_linear) throw std::invalid_argument("ONNX dense export requires a Linear layer");
    if (options.add_softmax_output && !final_feature_softmax) OnnxInt(emit("Softmax"), "axis", rank - 1);
    graph->mutable_node(graph->node_size() - 1)->set_output(0, "output");
    OnnxBatch(graph->add_input(), "input", input);
    OnnxBatch(graph->add_output(), "output", {static_cast<int64_t>(width)});
    if (proto.ByteSizeLong() > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::overflow_error("ONNX model exceeds the single protobuf size limit");
}

}  // namespace
#endif

ExportResult ModelExporter::ExportONNX(
    SequentialModel& model,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    ExportResult result;
    result.output_path = output_path;

    last_error_.clear();
    // ONNX is written from the built-in layers it recognises; an extension
    // node's computation is the extension's own code, so it would be dropped
    // and the file would describe another model (TOFIX125 P6).
    for (size_t i = 0; i < model.Size(); ++i) {
        const auto* extension = dynamic_cast<const GuardedExtensionModule*>(model.GetModule(i));
        if (!extension) continue;
        result.success = false;
        result.error_message = errors::FormatError(
            errors::Serialization::ExportFormatUnavailable,
            "The model has the extension node " + extension->NodeName() + " (" + extension->TypeId() +
                "); ONNX cannot describe its computation. Export a CyxWiz package (.cyxmodel) or Safetensors");
        last_error_ = result.error_message;
        return result;
    }

#ifndef CYXWIZ_HAS_ONNX_EXPORT
    if (model.Size() <= static_cast<size_t>((std::numeric_limits<int>::max)()))
        result.num_layers = static_cast<int>(model.Size());
    result.success = false;
    result.error_message = errors::FormatError(
        errors::Serialization::ExportFormatNotCompiled,
        "ONNX export support not compiled. Requested opset " +
            std::to_string(options.onnx_opset_version) +
            ". Build with CYXWIZ_ENABLE_ONNX=ON and ensure the onnx package is installed.");
    last_error_ = result.error_message;
    if (progress_cb) {
        progress_cb(0, 1, result.error_message);
    }
    return result;
#else
    try {
        if (progress_cb) progress_cb(0, 5, "Creating ONNX model...");

        onnx::ModelProto model_proto;
        if (progress_cb) progress_cb(1, 5, "Encoding modules and weights...");
        BuildOnnxStack(model_proto, model, options, result, true);
        if (progress_cb) progress_cb(4, 5, "Writing ONNX file...");

        // Serialize to file
        std::ofstream output_file(output_path, std::ios::binary);
        if (!output_file) {
            result.success = false;
            result.error_message = "Failed to open output file: " + output_path;
            last_error_ = result.error_message;
            return result;
        }

        if (!model_proto.SerializeToOstream(&output_file)) {
            result.success = false;
            result.error_message = "Failed to serialize ONNX model";
            last_error_ = result.error_message;
            return result;
        }

        output_file.close();
        if (!output_file) throw std::runtime_error("Failed to finish writing ONNX model");

        if (progress_cb) progress_cb(5, 5, "Export complete!");

        result.success = true;
        result.file_size_bytes = std::filesystem::file_size(output_path);

        spdlog::info("Exported model to ONNX: {} ({} layers, {} parameters, {} bytes)",
                     output_path, result.num_layers, result.num_parameters, result.file_size_bytes);

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("ONNX export failed: ") + e.what();
        last_error_ = result.error_message;
        spdlog::error("ONNX export failed: {}", e.what());
    }

    return result;
#endif
}

ExportResult ModelExporter::ExportSafetensors(
    IExecutableModel& model,
    const std::string& output_path,
    const ExportOptions& options,
    ProgressCallback progress_cb
) {
    ExportResult result;
    result.output_path = output_path;

    if (progress_cb) progress_cb(0, 3, "Preparing tensors...");

    try {
        // Safetensors format:
        // [8 bytes] header_size (little-endian u64)
        // [header_size bytes] JSON header with tensor metadata
        // [remaining] tensor data (contiguous, aligned)

        auto params = model.GetParameters();

        // Build header JSON
        nlohmann::json header;
        result.num_layers = ExportLayerCount(model.LayerCount());

        for (const auto& [name, tensor] : params) {
            nlohmann::json tensor_info;

            // Determine dtype string
            std::string dtype_str = "F32";
            switch (tensor.GetDataType()) {
                case DataType::Float32: dtype_str = "F32"; break;
                case DataType::Float64: dtype_str = "F64"; break;
                case DataType::Int32: dtype_str = "I32"; break;
                case DataType::Int64: dtype_str = "I64"; break;
                case DataType::UInt8: dtype_str = "U8"; break;
            }

            tensor_info["dtype"] = dtype_str;

            tensor_info["shape"] = GetTensorShape(tensor);

            // Offsets in bytes relative to the beginning of tensor data.
            const size_t start = result.total_tensor_bytes;
            const size_t bytes = CountExportTensor(result, tensor);
            if (bytes > static_cast<uintmax_t>((std::numeric_limits<std::streamsize>::max)()))
                throw std::overflow_error("Tensor is too large to write to Safetensors");
            tensor_info["data_offsets"] = {start, result.total_tensor_bytes};

            header[name] = tensor_info;
        }

        // Add metadata
        if (!options.model_name.empty() || !options.author.empty()) {
            nlohmann::json metadata;
            if (!options.model_name.empty()) metadata["model_name"] = options.model_name;
            if (!options.author.empty()) metadata["author"] = options.author;
            if (!options.description.empty()) metadata["description"] = options.description;
            header["__metadata__"] = metadata;
        }

        if (progress_cb) progress_cb(1, 3, "Writing header...");

        // Serialize header
        std::string header_str = header.dump();

        // Pad header to 8-byte alignment
        while (header_str.size() % 8 != 0) {
            header_str += ' ';
        }

        if (header_str.size() > static_cast<uintmax_t>((std::numeric_limits<std::streamsize>::max)()))
            throw std::overflow_error("Safetensors header is too large to write");
        const uint64_t header_size = header_str.size();

        // Write file
        std::ofstream file(output_path, std::ios::binary);
        if (!file) {
            result.success = false;
            result.error_message = "Failed to open output file: " + output_path;
            last_error_ = result.error_message;
            return result;
        }

        // Write header size (little-endian)
        file.write(reinterpret_cast<const char*>(&header_size), 8);

        // Write header
        file.write(header_str.c_str(), static_cast<std::streamsize>(header_size));

        if (progress_cb) progress_cb(2, 3, "Writing tensor data...");

        // The same map order used for the offsets, without copying key names.
        for (const auto& [name, tensor] : params) {
            file.write(static_cast<const char*>(tensor.ReadData()), static_cast<std::streamsize>(tensor.NumBytes()));
        }

        file.close();
        if (!file) throw std::runtime_error("Failed to write Safetensors file: " + output_path);

        if (progress_cb) progress_cb(3, 3, "Export complete!");

        result.success = true;
        result.file_size_bytes = std::filesystem::file_size(output_path);

        spdlog::info("Exported model to Safetensors: {} ({} tensors, {} bytes)",
                     output_path, params.size(), result.file_size_bytes);

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("Safetensors export failed: ") + e.what();
        last_error_ = result.error_message;
        spdlog::error("Safetensors export failed: {}", e.what());
    }

    return result;
}

ExportResult ModelExporter::ExportGGUF(
    SequentialModel& /*model*/,
    const std::string& output_path,
    const ExportOptions& /*options*/,
    ProgressCallback progress_cb
) {
    ExportResult result;
    result.output_path = output_path;

    // GGUF format is complex and primarily used for LLMs
    // Basic implementation here for simple models

    if (progress_cb) progress_cb(0, 1, "GGUF export...");

    result.success = false;
    result.error_message = "GGUF export is planned for future release. Use .cyxmodel or .safetensors for now.";
    last_error_ = result.error_message;

    return result;
}

std::vector<ModelFormat> ModelExporter::GetSupportedFormats() {
    std::vector<ModelFormat> formats = {
        ModelFormat::CyxModel,
        ModelFormat::Safetensors
    };

    // Note: Use CYXWIZ_HAS_ONNX_EXPORT (not CYXWIZ_HAS_ONNX) to distinguish between:
    // - CYXWIZ_HAS_ONNX: ONNX Runtime available for inference (model loading)
    // - CYXWIZ_HAS_ONNX_EXPORT: ONNX protobuf available for export (model saving)
    // On macOS, Runtime is ON (vendored binary) but Export is OFF (protobuf conflicts)
#ifdef CYXWIZ_HAS_ONNX_EXPORT
    formats.push_back(ModelFormat::ONNX);
#endif

    // GGUF support coming soon
    // formats.push_back(ModelFormat::GGUF);

    return formats;
}

bool ModelExporter::IsFormatSupported(ModelFormat format) {
    switch (format) {
        case ModelFormat::CyxModel:
            return true;
        case ModelFormat::Safetensors:
            return true;
        case ModelFormat::ONNX:
            // Use CYXWIZ_HAS_ONNX_EXPORT to check for model export capability
            // (not CYXWIZ_HAS_ONNX which only indicates inference runtime availability)
#ifdef CYXWIZ_HAS_ONNX_EXPORT
            return true;
#else
            return false;
#endif
        case ModelFormat::GGUF:
            return false;  // Not yet implemented
        default:
            return false;
    }
}

std::string ModelExporter::GetExtension(ModelFormat format) {
    return GetFormatExtension(format);
}

ModelFormat ModelExporter::DetectFormat(const std::string& path) {
    std::filesystem::path p(path);
    std::string ext = p.extension().string();
    return GetFormatFromExtension(ext);
}

bool ModelExporter::ValidateForExport(
    SequentialModel& model,
    ModelFormat format,
    std::string& error_message
) {
    // Check if model has any layers
    if (model.Size() == 0) {
        error_message = "Model has no layers";
        return false;
    }

    if (format == ModelFormat::ONNX) {
#ifdef CYXWIZ_HAS_ONNX_EXPORT
        try {
            onnx::ModelProto probe;
            ExportResult result;
            BuildOnnxStack(probe, model, {}, result, false);
            error_message.clear();
            return true;
        } catch (const std::exception& e) {
            error_message = e.what();
            return false;
        }
#else
        error_message = "ONNX export support not compiled";
        return false;
#endif
    }

    // Check if model has parameters
    auto params = model.GetParameters();
    if (params.empty()) {
        error_message = "Model has no trainable parameters";
        return false;
    }

    // Format-specific validation
    switch (format) {
        case ModelFormat::GGUF:
            error_message = "GGUF export not yet implemented";
            return false;

        default:
            break;
    }

    return true;
}

std::vector<uint8_t> ModelExporter::TensorToBytes(const Tensor& tensor, size_t num_bytes) {
    std::vector<uint8_t> bytes(num_bytes);

    const void* data = tensor.ReadData();
    if (data && num_bytes > 0) {
        std::memcpy(bytes.data(), data, num_bytes);
    }

    return bytes;
}

std::vector<int64_t> ModelExporter::GetTensorShape(const Tensor& tensor) {
    const auto& shape = tensor.Shape();
    std::vector<int64_t> result;
    result.reserve(shape.size());

    for (size_t dim : shape) {
        result.push_back(ExportDimension(dim));
    }

    return result;
}

ModelManifest ModelExporter::CreateManifest(
    size_t layer_count,
    bool layer_stack,
    const TrainingMetrics* metrics,
    const ExportOptions& options
) {
    ModelManifest manifest;

    manifest.version = "1.0";
    manifest.format = "cyxmodel";
    manifest.cyxwiz_version = "0.2.0";  // TODO: Get from version header

    // Timestamp
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&time_t));
    manifest.created = buf;

    // Model info
    manifest.model_name = options.model_name.empty() ? "Untitled Model" : options.model_name;
    manifest.model_type = layer_stack ? "SequentialModel" : "GraphModel";
    manifest.model_family = "";
    manifest.supports_generation = false;
    manifest.generation_output_contract = "";
    manifest.num_layers = ExportLayerCount(layer_count);

    // Training summary (if available)
    if (metrics) {
        manifest.epochs_trained = metrics->current_epoch;
        manifest.final_accuracy = metrics->train_accuracy;
        manifest.final_loss = metrics->train_loss;
    }

    // Metadata
    manifest.author = options.author;
    manifest.description = options.description;
    manifest.custom_metadata = options.custom_metadata;
    auto family_it = manifest.custom_metadata.find("model_family");
    if (family_it != manifest.custom_metadata.end()) {
        manifest.model_family = family_it->second;
    }
    auto supports_generation_it =
        manifest.custom_metadata.find("supports_generation");
    if (supports_generation_it != manifest.custom_metadata.end()) {
        const std::string value = supports_generation_it->second;
        manifest.supports_generation = value == "true" || value == "1";
    }
    auto contract_it =
        manifest.custom_metadata.find("generation_output_contract");
    if (contract_it != manifest.custom_metadata.end()) {
        manifest.generation_output_contract = contract_it->second;
    }
    if (options.include_tokenizer_assets &&
        !options.text_tokenizer_config_json.empty()) {
        manifest.custom_metadata["text_tokenizer"] = "packaged";
    }
    if (options.include_tokenizer_assets &&
        !options.text_tokenizer_vocab_path.empty()) {
        manifest.custom_metadata["text_vocabulary"] = "packaged";
    }

    return manifest;
}

TrainingConfig ModelExporter::CreateTrainingConfig(
    const Optimizer* optimizer,
    const TrainingMetrics* metrics
) {
    TrainingConfig config;

    if (optimizer) {
        // The training path supplies trained_config. A standalone export
        // may have only the optimizer, so use its exact checkpoint identity.
        config.learning_rate = static_cast<float>(optimizer->GetLearningRate());
        OptimizerState snapshot;
        std::string error;
        if (optimizer->ExportState(snapshot, error)) {
            config.optimizer_type = snapshot.optimizer_type;
            config.optimizer_options = std::move(snapshot.hyperparameters);
        } else {
            config.optimizer_type = "Unknown";
        }
    }

    if (metrics) {
        config.epochs = metrics->total_epochs;
        config.batch_size = 0;  // Unknown without the completed training configuration.
    }

    return config;
}

TrainingHistory ModelExporter::CreateTrainingHistory(const TrainingMetrics* metrics) {
    TrainingHistory history;

    if (metrics) {
        history.loss_history = metrics->loss_history;
        history.accuracy_history = metrics->accuracy_history;
        history.val_loss_history = metrics->val_loss_history;
        history.val_accuracy_history = metrics->val_accuracy_history;
        const RunMeasure* const measure = metrics->measure.get();
        if (measure) {
            history.measure = measure->key;
            history.measure_history = metrics->measure_history;
            history.val_measure_history = metrics->val_measure_history;
            history.best_val_measure = metrics->best_val_measure;
        }

        // The best epoch as the run judged it: by its own measure, else by its
        // validation loss, else (no validation) by the training loss.
        if (measure && measure->judges_run && !metrics->val_measure_history.empty()) {
            history.best_by = "val_" + measure->key;
            history.best_epoch = metrics->best_measure_epoch;
        } else if (!metrics->val_loss_history.empty()) {
            history.best_by = "val_loss";
            history.best_epoch = metrics->best_loss_epoch;
        }

        if (!history.loss_history.empty()) {
            auto min_it = std::min_element(history.loss_history.begin(), history.loss_history.end());
            history.best_loss = *min_it;
            if (history.best_by.empty()) {
                history.best_by = "loss";
                history.best_epoch = static_cast<int>(std::distance(history.loss_history.begin(), min_it)) + 1;
            }
        }

        if (!history.accuracy_history.empty()) {
            auto max_it = std::max_element(history.accuracy_history.begin(), history.accuracy_history.end());
            history.best_accuracy = *max_it;
        }
    }

    return history;
}

} // namespace cyxwiz
