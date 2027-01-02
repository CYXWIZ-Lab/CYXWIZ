#include "extension_node_registry.h"
#include "guarded_extension_module.h"
#include "model_builder.h"
#include "dense_optimizer_node.h"
#include "loss_ignore_index.h"
#include "label_policy.h"
#include "matching_pairs.h"
#include "noise_removal.h"
#include "frozen_layers.h"
#include "dense_activation_configuration_policy.h"
#include "prelu_configuration.h"
#include "error_codes.h"
#include "graph_executable_model.h"
#include "normalization_regularization_configuration_policy.h"
#include "recurrent_configuration_policy.h"
#include "sequence_layer_dimensions.h"
#include "tensor_index_select.h"
#include "sequence_projection_configuration_policy.h"
#include "attention_node_configuration.h"
#include <cyxwiz/attention_dimensions.h>
#include "upsampling_configuration_policy.h"
#include "spatial_head_module.h"
#include "stacked_metric_loss.h"
#include "cox_loss.h"
#include "audio_features.h"
#include "spatial_sequential_head.h"
#include "sequence_conv_section.h"
#include "sequence_length_readers.h"
#include "sequence_pool_layers.h"
#include "speaker_layers.h"
#include <arrayfire.h>
#include <cyxwiz/layers/paired_embeddings.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "quiet_build_log.h"

namespace {
// Engine policy strings -> backend block options (tofix112). The policy has
// already validated every value; an unknown value here is a programming error.
cyxwiz::TransformerBlockOptions ToTransformerBlockOptions(const cyxwiz::TransformerConfiguration& c) {
    cyxwiz::TransformerBlockOptions options;
    options.norm_type = c.norm_type == "rms_norm" ? cyxwiz::TransformerNormType::RMSNorm
                                                  : cyxwiz::TransformerNormType::LayerNorm;
    options.norm_eps = c.norm_eps;
    options.ffn_type = c.ffn_type == "gated" ? cyxwiz::TransformerFeedForwardType::Gated
                                             : cyxwiz::TransformerFeedForwardType::Mlp;
    options.ffn_bias = c.ffn_bias;
    if (!cyxwiz::TransformerFfnActivationFromName(c.ffn_activation, options.ffn_activation)) {
        throw std::runtime_error("TransformerDecoder ffn_activation '" + c.ffn_activation + "' is not mapped");
    }
    options.position_encoding = c.position_encoding == "rope" ? cyxwiz::TransformerPositionEncoding::Rope
                                                              : cyxwiz::TransformerPositionEncoding::External;
    options.rope_base = c.rope_base;
    if (c.position_encoding == "alibi") options.position_encoding = cyxwiz::TransformerPositionEncoding::Alibi;
    options.attention_bias = c.attention_bias;
    options.qk_norm = c.qk_norm;
    options.rope_fraction = c.rope_fraction;
    options.block_layout = c.block_layout == "parallel" ? cyxwiz::TransformerBlockLayout::Parallel
                                                        : cyxwiz::TransformerBlockLayout::Sequential;
    options.sandwich_norm = c.sandwich_norm;
    options.residual_init_scale = c.residual_init_scale;
    options.attn_logit_softcap = c.attn_logit_softcap;
    options.sliding_window = static_cast<int>(c.sliding_window);
    options.num_kv_heads = static_cast<int>(c.num_kv_heads);
    // Cyx Transformer Decoder (TOFIX124); the classic node leaves these at 1 / none.
    options.repeat = static_cast<int>(c.repeat);
    if (!cyxwiz::TransformerStepSignalFromName(c.step_signal, options.step_signal)) {
        throw std::runtime_error("CyxTransformerDecoder step_signal '" + c.step_signal + "' is not mapped");
    }
    return options;
}

// MultiHeadAttention node options (tofix112), validated by the policy.
cyxwiz::MultiHeadAttentionOptions ToMultiHeadAttentionOptions(const cyxwiz::TransformerConfiguration& c) {
    cyxwiz::MultiHeadAttentionOptions options;
    options.causal = c.causal;
    options.sliding_window = static_cast<int>(c.sliding_window);
    options.num_kv_heads = static_cast<int>(c.num_kv_heads);
    options.qk_norm = c.qk_norm;
    options.rope = c.position_encoding == "rope";
    options.rope_base = c.rope_base;
    options.rope_fraction = c.rope_fraction;
    options.alibi = c.position_encoding == "alibi";
    options.logit_softcap = c.attn_logit_softcap;
    return options;
}
}  // namespace


namespace cyxwiz {

namespace {

size_t ParseSizeParam(const CompiledLayer& layer,
                      const std::string& key,
                      size_t fallback) {
    auto it = layer.parameters.find(key);
    if (it == layer.parameters.end()) {
        return fallback;
    }
    try {
        return static_cast<size_t>(std::stoul(it->second));
    } catch (...) {
        return fallback;
    }
}

float ParseFloatParam(const CompiledLayer& layer,
                      const std::string& key,
                      float fallback) {
    auto it = layer.parameters.find(key);
    if (it == layer.parameters.end()) {
        return fallback;
    }
    try {
        return std::stof(it->second);
    } catch (...) {
        return fallback;
    }
}

bool ParseBoolParam(const CompiledLayer& layer,
                    const std::string& key,
                    bool fallback) {
    auto it = layer.parameters.find(key);
    if (it == layer.parameters.end()) {
        return fallback;
    }
    return it->second == "true" || it->second == "1";
}

std::string ParseStringParam(const CompiledLayer& layer,
                             const std::string& key,
                             const std::string& fallback = "");

Tensor LoadEmbeddingWeightsTextFile(const std::string& path,
                                    size_t expected_rows,
                                    size_t expected_cols);

std::string TrimAscii(std::string value) {
    auto is_space = [](unsigned char c) {
        return std::isspace(c) != 0;
    };
    value.erase(value.begin(),
                std::find_if(value.begin(), value.end(),
                             [&](char c) { return !is_space(static_cast<unsigned char>(c)); }));
    value.erase(std::find_if(value.rbegin(), value.rend(),
                             [&](char c) { return !is_space(static_cast<unsigned char>(c)); }).base(),
                value.end());
    return value;
}

std::string ToLowerAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value;
}

const std::string* FindLossParam(const TrainingConfiguration& config,
                                 std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        auto it = config.loss_params.find(key);
        if (it != config.loss_params.end()) {
            return &it->second;
        }
    }
    return nullptr;
}

// A saved numeric zero must go through the same range check as "0.0".
// Only the optional class-weight switch also uses "0" to mean disabled.
bool IsDefaultLossNumber(const std::string& value) {
    const std::string lower = ToLowerAscii(TrimAscii(value));
    return lower.empty() || lower == "none" || lower == "false" || lower == "off";
}

bool IsNeutralLossValue(const std::string& value) {
    return TrimAscii(value) == "0" || IsDefaultLossNumber(value);
}

std::vector<float> ParseFloatVectorLiteral(const std::string& raw,
                                           const char* context) {
    std::string value = raw;
    for (char& c : value) {
        if (c == '[' || c == ']' || c == '(' || c == ')' ||
            c == ',' || c == ';') {
            c = ' ';
        }
    }

    std::vector<float> values;
    std::istringstream in(value);
    std::string token;
    while (in >> token) {
        try {
            size_t parsed = 0;
            const float weight = std::stof(token, &parsed);
            if (parsed != token.size() || !std::isfinite(weight) ||
                weight < 0.0f) {
                throw std::runtime_error("invalid weight");
            }
            values.push_back(weight);
        } catch (...) {
            throw std::runtime_error(std::string(context) +
                                     " contains invalid float weight '" +
                                     token + "'");
        }
    }
    return values;
}

std::vector<float> ResolveCrossEntropyClassWeights(
    const TrainingConfiguration& config, const LabelPolicy* labels) {
    const std::string* class_weight =
        FindLossParam(config, {"class_weight"});
    const std::string* explicit_weights =
        FindLossParam(config, {"class_weights", "weight", "weights"});

    if (class_weight && IsNeutralLossValue(*class_weight)) {
        return {};
    }

    if (class_weight) {
        const std::string mode = ToLowerAscii(TrimAscii(*class_weight));
        if (mode == "balanced") {
            // The run's label policy worked them out from its Train part's
            // class counts (RunLabelPolicy, TOFIX242 2.4c). Without one there
            // is no Train part to count (a compile, the model build before
            // the run's data is read, a synthetic debug sample): that loss is
            // unweighted and never the run's, so nothing is logged for it.
            // The run builds its loss with the policy, the Local Debug step
            // and Run Test with theirs; a training run without weights stops
            // instead (TrainingExecutor, TOFIX223 0.16).
            if (labels && !labels->class_weights.empty()) return labels->class_weights;
            return {};
        }
        if (mode == "manual") {
            if (!explicit_weights || IsNeutralLossValue(*explicit_weights)) {
                throw std::runtime_error(
                    "CrossEntropy class_weight=manual requires class_weights");
            }
        } else if (!explicit_weights) {
            explicit_weights = class_weight;
        }
    }

    if (!explicit_weights || IsNeutralLossValue(*explicit_weights)) {
        return {};
    }

    std::vector<float> weights =
        ParseFloatVectorLiteral(*explicit_weights,
                                "CrossEntropy class_weights");
    const size_t expected_classes =
        config.output_size > 0
            ? config.output_size
            : config.preprocessing.num_classes;
    if (expected_classes > 0 && weights.size() != expected_classes) {
        throw std::runtime_error(
            "CrossEntropy class_weights size (" +
            std::to_string(weights.size()) +
            ") does not match class/output count (" +
            std::to_string(expected_classes) + ")");
    }
    return weights;
}

float ResolveBCEWithLogitsPosWeight(const TrainingConfiguration& config) {
    const std::string* value = FindLossParam(config, {"pos_weight"});
    if (!value || IsDefaultLossNumber(*value)) {
        return 1.0f;
    }
    const std::string text = TrimAscii(*value);
    try {
        size_t parsed = 0;
        const float pos_weight = std::stof(text, &parsed);
        if (parsed != text.size() || !std::isfinite(pos_weight) ||
            pos_weight <= 0.0f) {
            throw std::runtime_error("invalid pos_weight");
        }
        return pos_weight;
    } catch (...) {
        throw std::runtime_error(
            "BCEWithLogits pos_weight must be a positive finite float");
    }
}

// CrossEntropy and BCEWithLogits share label_smoothing in [0, 1).
float ResolveLabelSmoothing(const TrainingConfiguration& config) {
    const std::string* value = FindLossParam(config, {"label_smoothing"});
    if (!value || IsDefaultLossNumber(*value)) {
        return 0.0f;
    }
    const std::string text = TrimAscii(*value);
    try {
        size_t parsed = 0;
        const float smoothing = std::stof(text, &parsed);
        if (parsed != text.size() || !std::isfinite(smoothing) ||
            smoothing < 0.0f || smoothing >= 1.0f) {
            throw std::runtime_error("invalid label_smoothing");
        }
        return smoothing;
    } catch (...) {
        throw std::runtime_error(
            config.GetLossName() + " label_smoothing must be a finite float in [0, 1)");
    }
}

float ResolveLossFloatParam(const TrainingConfiguration& config,
                            const char* key,
                            float fallback,
                            float min_value,
                            const char* context) {
    const std::string* value = FindLossParam(config, {key});
    if (!value || IsDefaultLossNumber(*value)) {
        return fallback;
    }
    const std::string text = TrimAscii(*value);
    try {
        size_t parsed = 0;
        const float parsed_value = std::stof(text, &parsed);
        if (parsed != text.size() || !std::isfinite(parsed_value) ||
            parsed_value < min_value) {
            throw std::runtime_error("invalid float");
        }
        return parsed_value;
    } catch (...) {
        throw std::runtime_error(std::string(context) +
                                 " must be a finite float >= " +
                                 std::to_string(min_value));
    }
}

Reduction ResolveLossReduction(const TrainingConfiguration& config) {
    const std::string* value = FindLossParam(config, {"reduction"});
    if (!value) {
        return Reduction::Mean;
    }
    const std::string mode = ToLowerAscii(TrimAscii(*value));
    if (mode.empty() || mode == "false" || mode == "0" || mode == "off") {
        return Reduction::Mean;
    }
    if (mode == "mean") {
        return Reduction::Mean;
    }
    if (mode == "sum") {
        return Reduction::Sum;
    }
    if (mode == "none") {
        return Reduction::None;
    }
    throw std::runtime_error(
        "Loss reduction must be one of: mean, sum, none");
}

const char* ReductionName(Reduction reduction) {
    switch (reduction) {
        case Reduction::Mean: return "mean";
        case Reduction::Sum: return "sum";
        case Reduction::None: return "none";
    }
    return "mean";
}

TensorMaskOp ParseTensorMaskOp(const CompiledLayer& layer) {
    auto it = layer.parameters.find("op");
    const std::string op = it != layer.parameters.end() ? it->second : ">";

    if (layer.type == gui::NodeType::TensorLogicalMask) {
        return TensorMaskOp::LogicalNot;
    }
    if (op == ">=") return TensorMaskOp::CompareGreaterEqual;
    if (op == "<") return TensorMaskOp::CompareLess;
    if (op == "<=") return TensorMaskOp::CompareLessEqual;
    if (op == "==") return TensorMaskOp::CompareEqual;
    if (op == "!=") return TensorMaskOp::CompareNotEqual;
    return TensorMaskOp::CompareGreater;
}

// The type of the layer that will consume layer i's output. Extension
// layers (TOFIX125) that keep their input's shape, such as an elementwise
// activation, are looked through: the layer before one sizes its output for
// the layer after it. Unknown when nothing follows.
gui::NodeType NextConsumerType(const TrainingConfiguration& config, size_t i) {
    for (size_t j = i + 1; j < config.layers.size(); ++j) {
        const auto& next = config.layers[j];
        if (next.type == gui::NodeType::PluginCustom && next.output_shape == next.input_shape) {
            continue;
        }
        return next.type;
    }
    return gui::NodeType::Unknown;
}

// The feature width a sequence layer (LSTM, GRU, RNN, attention, transformer)
// reads: the last dimension of its compiled [sequence, features] input, else
// the running width. After a Reshape the running width is still the whole row
// (18 for a [6, 3] reshape), so these layers were built for 18 features and
// failed on the first batch (TOFIX228 1.5b, the level 2 oracle).
size_t SequenceInputFeatures(const CompiledLayer& layer, size_t running_width) {
    return layer.input_shape.size() >= 2 && layer.input_shape.back() > 0 ? layer.input_shape.back() : running_width;
}


// A Squeeze-Excitation's settings and the module's options from them.
struct SqueezeExcitationBuild {
    spatial::SqueezeExcitationSettings settings;
    SqueezeExcitationOptions options;
};

// VisitModelLayers' run of the builder: `model` holds one layer at a time.
struct LayerWalk {
    const std::vector<bool>& describe;
    const BuiltLayerVisitor& visit;
};
// Of dropped layers, before their memory goes back to the device.
constexpr size_t kWalkKeepsBytes = size_t{64} << 20;

// The values of a row of `steps` steps. 0 steps: their number is not known (a
// sound model read back without its recordings), and Compile then lets only
// layers follow that take any number of steps, so none of them reads this.
size_t ValuesOfSteps(size_t steps, size_t width, const char* layer) {
    const size_t values = attention_dimensions::Elements({steps ? steps : 1, width}, layer);
    return steps ? values : 0;
}

// Populate `model` with modules per config.layers. Returns false if
// config produced zero layers. Logging is identical to the pre-extraction
// path so existing training regression tests still match on log output.
bool BuildSequential(
    SequentialModel& model,
    const TrainingConfiguration& config,
    std::vector<BuiltModuleProvenance>* provenance,
    const LayerWalk* walk = nullptr) {
    CYXWIZ_BUILDER_INFO("TrainingExecutor: Building model from {} layer configs", config.layers.size());

    if (provenance) {
        provenance->clear();
        provenance->reserve(config.layers.size());
    }

    // Track input size for each layer
    size_t current_input_size = config.input_size;
    size_t current_sequence_length = config.input_size > 0 ? config.input_size : 1;
    const auto spatial_head = ResolveSpatialSequentialHead(config);
    // The 1-D layers (Conv1D, its pools, Batch Norm and global pool) run on a
    // Conv1D section's [L,C,N], or on [N,L,C], each with the windows of its own
    // path (sequence_paths.h): a graph that branches, and a chain without such a
    // section. The recurrent and attention layers after them read their rows'
    // lengths through the same windows.
    const bool on_paths = RunsOnSequencePaths(config);
    const auto sequence_section = ResolveSequenceConvSection(config);
    const SequencePaths sequence_paths = ResolveSequencePaths(config);
    const SequenceTimeAxis sequence_axis = on_paths ? SequenceTimeAxis::BatchFirst : SequenceTimeAxis::TimeFirst;
    const auto sequence_sample = [&](size_t i) -> std::vector<size_t> {  // [L, C], or empty
        if (on_paths) return config.layers[i].input_shape;
        return sequence_section && i < sequence_section->input_shapes.size() ? sequence_section->input_shapes[i]
                                                                             : std::vector<size_t>{};
    };
    const auto windows_before = [&](size_t i) -> std::vector<SequenceWindow> {
        if (on_paths) return sequence_paths.inputs[i].LengthWindows();
        return sequence_section && i < sequence_section->windows.size() ? sequence_section->windows[i]
                                                                        : std::vector<SequenceWindow>{};
    };
    // Adds layer i's module, which reads its rows' lengths through the windows before it.
    const auto add_length_reader = [&](size_t i, auto module) {
        module->SetLengthWindows(windows_before(i));
        model.AddModule(std::move(module));
    };

    // Audio features are [N, frames, bins]: the layer that reads them first
    // takes one frame's bins (LSTM / GRU / RNN, attention, Layer Norm), unless
    // it takes the whole sample, as Flatten and Reshape do.
    if (ReadsFrameSequences(config)) {
        current_sequence_length = config.input_shape[0];
        const auto first = std::find_if(config.layers.begin(), config.layers.end(), [](const CompiledLayer& layer) {
            return !spatial::IsShapePreservingLayer(layer.type);
        });
        const bool whole_sample = first == config.layers.end() || first->type == gui::NodeType::Flatten ||
                                  first->type == gui::NodeType::Reshape || first->type == gui::NodeType::View;
        if (!whole_sample) current_input_size = config.input_shape[1];
    }

    std::optional<size_t> table_module;  // the last Embedding, for a projection that shares its table
    size_t table_rows = 0, table_width = 0;
    size_t dropped_modules = 0;  // by a walk, before this layer
    size_t dropped_bytes = 0;    // of them, not given back to the device yet
    for (size_t i = 0; i < config.layers.size(); ++i) {
        const auto& layer_cfg = config.layers[i];
        const size_t module_count_before = model.Size();
        // A layer a walk asks to describe: its module's name instead of the module
        const bool describe = walk && walk->describe[i];
        std::string described;

        DenseActivationConfiguration dense_activation_configuration;
        if (const auto reason = ResolveDenseActivationConfiguration(
                layer_cfg.type, layer_cfg.parameters,
                dense_activation_configuration, layer_cfg.units,
                layer_cfg.negative_slope, layer_cfg.alpha)) {
            throw std::runtime_error(
                "invalid layer configuration at index " +
                std::to_string(i) + ": " + *reason);
        }

        if (const auto reason = InvalidRecurrentDimensions(layer_cfg.type, layer_cfg.parameters)) {
            throw std::runtime_error("invalid layer configuration at index " + std::to_string(i) + ": " + *reason);
        }
        if (const auto reason =
                ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                    layer_cfg.type, layer_cfg.parameters)) {
            throw std::runtime_error(
                "unsupported layer configuration at index " +
                std::to_string(i) + ": " + *reason);
        }
        if (const auto reason =
                ResolveInvalidSequenceProjectionConfigurationReason(
                    layer_cfg.type, layer_cfg.parameters)) {
            throw std::runtime_error(
                "invalid layer configuration at index " +
                std::to_string(i) + ": " + *reason);
        }
        NormalizationRegularizationConfiguration
            normalization_regularization_configuration;
        if (const auto reason =
                ResolveNormalizationRegularizationConfiguration(
                    layer_cfg.type, layer_cfg.parameters,
                    normalization_regularization_configuration)) {
            throw std::runtime_error(
                "invalid layer configuration at index " +
                std::to_string(i) + ": " + *reason);
        }
        TransformerConfiguration transformer_configuration;
        if (const auto reason = ResolveTransformerConfiguration(
                layer_cfg.type, layer_cfg.parameters,
                transformer_configuration)) {
            throw std::runtime_error(
                "invalid layer configuration at index " +
                std::to_string(i) + ": " + *reason);
        }

        // A Reshape or another branch can change the step count without
        // going through an embedding. Use the compiled edge's own length.
        if (layer_cfg.input_shape.size() == 2 && layer_cfg.input_shape.front() &&
            (layer_cfg.type == gui::NodeType::TransformerEncoder || gui::IsDecoderBlockNode(layer_cfg.type) ||
             layer_cfg.type == gui::NodeType::MultiHeadAttention || layer_cfg.type == gui::NodeType::CrossAttention ||
             layer_cfg.type == gui::NodeType::LinearAttention)) {
            current_sequence_length = layer_cfg.input_shape.front();
        }

        // A branched graph (TOFIX140 A2): a layer reads the width of the pin
        // that feeds it, not the output of the layer before it in sort order. So
        // does a chain on sequence paths, whose layers keep their steps.
        if (on_paths && !layer_cfg.input_shape.empty() && layer_cfg.input_shape.size() <= 2) {
            current_input_size = layer_cfg.input_shape.back();
        }

        // Rows that hold an [L, C] sequence channel-major (time-series windows:
        // torch [N, C, L]) reach a first recurrent layer, or a first Conv1D or
        // 1-D pool on sequence paths, as [N, L, C] time steps, as torch's
        // x.view(N, C, L).transpose(1, 2) (TOFIX223 0.20, audit SEQ-01: they
        // reached LSTM / GRU / RNN as [N, L*C] rows and the layer threw on the
        // first batch). A graph that branches turns them on the edge
        // (CompiledGraphEdge::rows_as_steps).
        if (const auto rows = i == 0 ? ChainRowsAsSteps(config) : std::vector<size_t>{}; !rows.empty()) {
            model.Add<ReshapeModule>(std::vector<size_t>{rows[1], rows[0]});
            model.Add<PermuteModule>(std::vector<int>{1, 0});
            current_input_size = rows[1];
            CYXWIZ_BUILDER_INFO("  [{}] rows -> [{} steps, {} features]", i, rows[0], rows[1]);
        }

        switch (layer_cfg.type) {
            case gui::NodeType::Dense: {
                const size_t out_features =
                    dense_activation_configuration.dense_units;
                if (describe) described = "Linear";
                else model.Add<LinearModule>(current_input_size, out_features, true);
                CYXWIZ_BUILDER_INFO("  [{}] Linear({} -> {})", i, current_input_size, out_features);
                current_input_size = out_features;
                break;
            }

            case gui::NodeType::Concatenate: {
                if (!ParseBoolParam(layer_cfg, "sequence_feature_fusion", false)) {
                    spdlog::warn(
                        "  [{}] Concatenate is not supported in SequentialModel",
                        i);
                    break;
                }
                if (i != 0) {
                    throw std::runtime_error(
                        "sequence feature fusion must be the first model layer");
                }

                size_t word_num_embeddings =
                    ParseSizeParam(layer_cfg, "word_num_embeddings",
                                   ParseSizeParam(layer_cfg, "num_embeddings", 10000));
                size_t word_embedding_dim =
                    ParseSizeParam(layer_cfg, "word_embedding_dim",
                                   ParseSizeParam(layer_cfg, "embedding_dim", 256));
                size_t pos_num_embeddings =
                    ParseSizeParam(layer_cfg, "pos_num_embeddings", 128);
                size_t pos_embedding_dim =
                    ParseSizeParam(layer_cfg, "pos_embedding_dim", 32);

                if (word_num_embeddings < 2) word_num_embeddings = 2;
                if (pos_num_embeddings < 2) pos_num_embeddings = 2;
                if (word_embedding_dim < 1) word_embedding_dim = 1;
                if (pos_embedding_dim < 1) pos_embedding_dim = 1;

                int word_padding_idx = -1;
                if (auto it = layer_cfg.parameters.find("word_padding_idx");
                    it != layer_cfg.parameters.end()) {
                    try { word_padding_idx = std::stoi(it->second); }
                    catch (...) {}
                }
                int pos_padding_idx = -1;
                if (auto it = layer_cfg.parameters.find("pos_padding_idx");
                    it != layer_cfg.parameters.end()) {
                    try { pos_padding_idx = std::stoi(it->second); }
                    catch (...) {}
                }

                model.Add<SequenceFeatureFusionModule>(
                    word_num_embeddings,
                    word_embedding_dim,
                    pos_num_embeddings,
                    pos_embedding_dim,
                    word_padding_idx,
                    pos_padding_idx);
                current_sequence_length =
                    config.input_size > 0 ? config.input_size : 1;
                current_input_size = word_embedding_dim + pos_embedding_dim;
                CYXWIZ_BUILDER_INFO(
                    "  [{}] SequenceFeatureFusion(word={}x{}, pos={}x{}) - "
                    "output [batch, seq_len={}, features={}]",
                    i,
                    word_num_embeddings,
                    word_embedding_dim,
                    pos_num_embeddings,
                    pos_embedding_dim,
                    current_sequence_length,
                    current_input_size);
                break;
            }

            case gui::NodeType::Embedding: {
                // Read num_embeddings (vocab size) and embedding_dim from
                // the generic parameters map. Defaults cover the case
                // where the dialog-created node still has its factory
                // defaults (10000 / 256). Both params come from the
                // node editor's Properties panel.
                size_t num_embeddings = 10000;
                size_t embedding_dim = kDefaultEmbeddingWidth;
                auto ne_it = layer_cfg.parameters.find("num_embeddings");
                if (ne_it != layer_cfg.parameters.end()) {
                    try { num_embeddings = static_cast<size_t>(std::stoi(ne_it->second)); }
                    catch (...) {}
                }
                auto ed_it = layer_cfg.parameters.find("embedding_dim");
                if (ed_it != layer_cfg.parameters.end()) {
                    try { embedding_dim = static_cast<size_t>(std::stoi(ed_it->second)); }
                    catch (...) {}
                }

                if (num_embeddings < 2) num_embeddings = 2;
                if (embedding_dim < 1) embedding_dim = 1;

                int padding_idx = -1;
                auto pad_it = layer_cfg.parameters.find("padding_idx");
                if (pad_it != layer_cfg.parameters.end()) {
                    try { padding_idx = std::stoi(pad_it->second); }
                    catch (...) {}
                }

                const std::string weights_file =
                    ParseStringParam(layer_cfg, "weights_file",
                        ParseStringParam(layer_cfg, "embedding_weights_file"));
                const bool freeze_embedding =
                    ParseBoolParam(layer_cfg, "freeze", false);
                const float max_norm =
                    ParseFloatParam(layer_cfg, "max_norm", 0.0f);

                if (!weights_file.empty()) {  // built either way: only the file says whether it fits
                    auto embedding = std::make_unique<EmbeddingModule>(
                        num_embeddings, embedding_dim, padding_idx, max_norm);
                    try {
                        Tensor weights = LoadEmbeddingWeightsTextFile(
                            weights_file, num_embeddings, embedding_dim);
                        embedding->LoadPretrainedWeights(weights, freeze_embedding);
                        CYXWIZ_BUILDER_INFO("  [{}] Loaded embedding weights from '{}'{}",
                                     i, weights_file,
                                     freeze_embedding ? " (frozen)" : "");
                    } catch (const std::exception& e) {
                        throw std::runtime_error(
                            "Embedding layer failed to load weights_file '" +
                            weights_file + "': " + e.what());
                    }
                    model.AddModule(std::move(embedding));
                } else if (describe) {
                    described = "Embedding";
                } else {
                    model.Add<EmbeddingModule>(num_embeddings, embedding_dim,
                                               padding_idx, max_norm);
                }

                table_module = dropped_modules + module_count_before;
                table_rows = num_embeddings;
                table_width = embedding_dim;

                // Shape tracking: input is [batch, seq_len] with
                // current_input_size = seq_len. Embedding output is
                // [batch, seq_len, embedding_dim].
                //
                // Lookahead: if the next layer is a recurrent layer
                // (LSTM / GRU / RNN) or TransformerEncoder, keep
                // current_input_size = embedding_dim because the sequence
                // layer's
                // `input_size` is the per-timestep feature count, not
                // the flattened sequence length. Otherwise collapse
                // to seq_len * embedding_dim so the downstream
                // Flatten/Dense head gets the right feature count
                // even if the user didn't drop a Flatten node.
                const size_t seq_len = current_input_size;
                current_sequence_length = seq_len > 0 ? seq_len : 1;
                bool next_is_recurrent = false;
                if (i + 1 < config.layers.size()) {
                    const auto nt = NextConsumerType(config, i);
                    if (nt == gui::NodeType::LSTM ||
                        nt == gui::NodeType::GRU  ||
                        nt == gui::NodeType::RNN  ||
                        nt == gui::NodeType::LayerNorm ||
                        nt == gui::NodeType::PositionalEncoding ||
                        nt == gui::NodeType::MultiHeadAttention ||
                        nt == gui::NodeType::CrossAttention ||
                        nt == gui::NodeType::LinearAttention ||
                        nt == gui::NodeType::LengthRegulator ||
                        nt == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(nt) ||
                        nt == gui::NodeType::TimeDistributed) {
                        next_is_recurrent = true;
                    }
                }
                if (next_is_recurrent) {
                    CYXWIZ_BUILDER_INFO("  [{}] Embedding({} x {}) — shape "
                                 "[seq_len={}] -> [seq_len={}, embed={}], "
                                 "next layer is recurrent: input_size={} "
                                 "(per-timestep features)",
                                 i, num_embeddings, embedding_dim,
                                 seq_len, seq_len, embedding_dim,
                                 embedding_dim);
                    current_input_size = embedding_dim;
                } else {
                    const size_t new_size = ValuesOfSteps(seq_len, embedding_dim, "Embedding");
                    CYXWIZ_BUILDER_INFO("  [{}] Embedding({} x {}) — shape "
                                 "[seq_len={}] -> [seq_len={}, embed={}], "
                                 "next Flatten/Dense sees {} features",
                                 i, num_embeddings, embedding_dim,
                                 seq_len, seq_len, embedding_dim, new_size);
                    current_input_size = new_size;
                }
                break;
            }

            case gui::NodeType::LSTM: {
                const auto hidden_size = ParseSizeParam(layer_cfg, "hidden_size", kDefaultRecurrentWidth);
                const auto num_layers = ParseSizeParam(layer_cfg, "num_layers", 1);
                const bool bidirectional = ParseBoolParam(layer_cfg, "bidirectional", false);
                const bool return_sequences = ParseBoolParam(layer_cfg, "return_sequences", false);

                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                add_length_reader(i, std::make_unique<LSTMModule>(current_input_size, hidden_size, num_layers,
                                                                  bidirectional, return_sequences,
                                                                  RecurrentDropout(layer_cfg.parameters)));

                const size_t output_features = hidden_size *
                                               (bidirectional ? 2 : 1);
                CYXWIZ_BUILDER_INFO("  [{}] LSTM(in={}, hidden={}, layers={}, "
                             "bidir={}, return_seq={}) — output "
                             "[batch, {}] ({} features)",
                             i, current_input_size, hidden_size,
                             num_layers, bidirectional, return_sequences,
                             output_features, output_features);
                current_input_size = output_features;
                break;
            }

            case gui::NodeType::GRU: {
                const auto hidden_size = ParseSizeParam(layer_cfg, "hidden_size", kDefaultRecurrentWidth);
                const auto num_layers = ParseSizeParam(layer_cfg, "num_layers", 1);
                const bool bidirectional = ParseBoolParam(layer_cfg, "bidirectional", false);
                const bool return_sequences = ParseBoolParam(layer_cfg, "return_sequences", false);

                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                add_length_reader(i, std::make_unique<GRUModule>(current_input_size, hidden_size, num_layers,
                                                                 bidirectional, return_sequences,
                                                                 RecurrentDropout(layer_cfg.parameters)));

                const size_t output_features = hidden_size *
                                               (bidirectional ? 2 : 1);
                CYXWIZ_BUILDER_INFO("  [{}] GRU(in={}, hidden={}, layers={}, "
                             "bidir={}, return_seq={}) — output "
                             "[batch, {}] ({} features)",
                             i, current_input_size, hidden_size,
                             num_layers, bidirectional, return_sequences,
                             output_features, output_features);
                current_input_size = output_features;
                break;
            }

            case gui::NodeType::RNN: {
                // tofix68 Studio RNN wiring; bidirectional uses RNNModule's
                // split path, dropout as LSTM / GRU (PyTorch's rules).
                const auto hidden_size = ParseSizeParam(layer_cfg, "hidden_size", kDefaultRecurrentWidth);
                const auto num_layers = ParseSizeParam(layer_cfg, "num_layers", 1);
                const bool bidirectional = ParseBoolParam(layer_cfg, "bidirectional", false);
                const bool return_sequences = ParseBoolParam(layer_cfg, "return_sequences", false);
                const auto nonlinearity = RnnNonlinearity(layer_cfg.parameters);

                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                add_length_reader(i, std::make_unique<RNNModule>(current_input_size, hidden_size, num_layers,
                                                                 return_sequences, nonlinearity, bidirectional,
                                                                 RecurrentDropout(layer_cfg.parameters)));

                const size_t output_features =
                    hidden_size * (bidirectional ? 2 : 1);
                CYXWIZ_BUILDER_INFO("  [{}] RNN(in={}, hidden={}, layers={}, "
                             "nonlinearity={}, bidir={}, return_seq={}) — "
                             "output [batch, {}]",
                             i, current_input_size, hidden_size,
                             num_layers, nonlinearity, bidirectional,
                             return_sequences, output_features);
                current_input_size = output_features;
                break;
            }

            case gui::NodeType::TransformerEncoder: {
                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                const size_t d_model = current_input_size > 0
                    ? current_input_size
                    : transformer_configuration.model_width;
                if (transformer_configuration.model_width != d_model) {
                    throw std::runtime_error(
                        "TransformerEncoder d_model does not match incoming "
                        "feature width");
                }
                if (d_model % transformer_configuration.num_heads != 0) {
                    throw std::runtime_error(
                        "TransformerEncoder incoming feature width must be "
                        "divisible by num_heads");
                }

                add_length_reader(i, std::make_unique<TransformerEncoderModule>(
                    d_model,
                    transformer_configuration.num_heads,
                    transformer_configuration.feedforward_width,
                    transformer_configuration.dropout,
                    transformer_configuration.norm_first,
                    transformer_configuration.ffn_dropout));

                bool next_is_transformer = false;
                if (i + 1 < config.layers.size()) {
                    next_is_transformer =
                        NextConsumerType(config, i) == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(NextConsumerType(config, i)) ||
                        NextConsumerType(config, i) == gui::NodeType::MultiHeadAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LinearAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LayerNorm ||
                        NextConsumerType(config, i) == gui::NodeType::TimeDistributed;
                }

                const auto downstream_features =
                    ValuesOfSteps(current_sequence_length, d_model, "TransformerEncoder");
                CYXWIZ_BUILDER_INFO("  [{}] TransformerEncoder(d_model={}, heads={}, "
                             "ff={}, dropout={}) - output [batch, {}, {}]",
                             i, d_model, transformer_configuration.num_heads,
                             transformer_configuration.feedforward_width,
                             transformer_configuration.dropout,
                             current_sequence_length, d_model);
                current_input_size = next_is_transformer
                    ? d_model
                    : downstream_features;
                break;
            }

            case gui::NodeType::CrossAttention: {
                // Query over Key / Value (TOFIX140 Group C); the graph runtime
                // feeds its three inputs (CrossAttentionModule::ForwardInputs).
                const auto param = [&](const char* key, const char* fallback) {
                    const auto it = layer_cfg.parameters.find(key);
                    return it == layer_cfg.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
                };
                const auto attention = ReadAttentionNodeConfiguration(layer_cfg.type, layer_cfg.parameters);
                const size_t embed_dim = static_cast<size_t>(attention.width);
                const size_t heads = static_cast<size_t>(attention.heads);
                const float dropout = attention.dropout;
                const std::string bias = param("use_bias", "true");
                if (current_input_size > 0 && current_input_size != embed_dim) {
                    throw std::runtime_error("CrossAttention embed_dim does not match the Query width");
                }
                if (heads == 0 || embed_dim % heads != 0) {
                    throw std::runtime_error("CrossAttention embed_dim must be divisible by num_heads");
                }
                auto module = std::make_unique<CrossAttentionModule>(embed_dim, heads, dropout,
                                                                      bias != "false" && bias != "0");
                // ResolveSequencePaths::inputs is the Query path. A Conv1D
                // before Key or Value changes those lengths independently.
                if (on_paths && HasSequenceWindowLayer(config)) {
                    const auto& plan = config.graph_plan;
                    const auto node = std::find_if(plan.nodes.begin(), plan.nodes.end(),
                        [&](const auto& n) { return n.node_id == layer_cfg.node_id; });
                    if (node != plan.nodes.end() && node->input_pin_ids.size() == 3) {
                        for (const auto& edge : plan.edges) {
                            if (edge.to_node_id != node->node_id) continue;
                            const auto from = sequence_paths.outputs.find(edge.from_node_id);
                            if (from == sequence_paths.outputs.end()) continue;
                            if (edge.to_pin_id == node->input_pin_ids[1])
                                module->SetLengthWindowsAt(CrossAttentionModule::kKeyLengthsSlot, from->second.LengthWindows());
                            if (edge.to_pin_id == node->input_pin_ids[2])
                                module->SetLengthWindowsAt(CrossAttentionModule::kValueLengthsSlot, from->second.LengthWindows());
                        }
                    }
                }
                model.AddModule(std::move(module));
                CYXWIZ_BUILDER_INFO("  [{}] CrossAttention(embed_dim={}, heads={}, dropout={})", i, embed_dim,
                                    heads, dropout);
                current_input_size = embed_dim;
                break;
            }

            case gui::NodeType::LengthRegulator: {
                // Token vectors repeated by their frames (TOFIX251 251.16); the
                // graph runtime feeds its three inputs
                // (LengthRegulatorModule::ForwardInputs). No weights; the width
                // stays the Encodings'.
                const auto param = [&](const char* key, const char* fallback) {
                    const auto it = layer_cfg.parameters.find(key);
                    return it == layer_cfg.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
                };
                const auto form = param("predicted_form", "log1p") == "frames"
                                      ? LengthRegulatorModule::PredictedForm::Frames
                                      : LengthRegulatorModule::PredictedForm::Log1p;
                const float scale = std::stof(param("duration_scale", "1.0"));
                model.Add<LengthRegulatorModule>(form, scale);
                CYXWIZ_BUILDER_INFO("  [{}] LengthRegulator(predicted={}, duration_scale={})", i,
                                    param("predicted_form", "log1p"), scale);
                break;
            }

            case gui::NodeType::MonotonicAlignment: {
                // Each character's frames along the best monotonic path
                // (TOFIX251 251.16a); the graph runtime feeds its two inputs
                // (MonotonicAlignmentModule::ForwardInputs). No weights, no
                // gradient, no settings.
                model.Add<MonotonicAlignmentModule>();
                CYXWIZ_BUILDER_INFO("  [{}] MonotonicAlignment", i);
                break;
            }

            case gui::NodeType::DurationAverage: {
                // One value per character of the recordings' values (TOFIX251
                // 251.20b); the graph runtime feeds its four inputs
                // (DurationAverageModule::ForwardInputs). No weights, no
                // gradient, no settings.
                model.Add<DurationAverageModule>();
                CYXWIZ_BUILDER_INFO("  [{}] DurationAverage", i);
                break;
            }

            case gui::NodeType::ApplyMask: {
                // The noisy sound's spectrum times the mask, back to sound
                // (TOFIX251 251.21d); the graph runtime feeds its two inputs
                // (ApplyMaskModule::ForwardInputs). Compile kept the frames of
                // the mask's Spectrogram with the layer.
                ApplyMaskSettings settings;
                if (const std::string error = ReadApplyMask(layer_cfg.parameters, settings); !error.empty())
                    throw std::invalid_argument("Apply Mask '" + layer_cfg.name + "': " + error);
                model.Add<ApplyMaskModule>(settings.frames, settings.kind);
                static_cast<ApplyMaskModule*>(model.GetModule(model.Size() - 1))->SetSoundGradient(settings.sound_gradient);
                CYXWIZ_BUILDER_INFO("  [{}] ApplyMask({}, n_fft={}, win_length={}, hop_length={})", i,
                                    kMaskKindWords[static_cast<size_t>(settings.kind)], settings.frames.n_fft,
                                    settings.frames.WinLength(), settings.frames.HopLength());
                break;
            }

            case gui::NodeType::PairedEmbeddings: {
                // The end of two encoders (TOFIX222); the graph runtime feeds
                // A and B (PairedEmbeddings::ForwardInputs).
                PairedEmbeddingsSettings settings;
                if (const std::string error = ReadPairedEmbeddings(layer_cfg.parameters, settings); !error.empty())
                    throw std::invalid_argument("Paired Embeddings '" + layer_cfg.name + "': " + error);
                model.Add<PairedEmbeddings>(settings.form, settings.start_scale, settings.start_bias);
                CYXWIZ_BUILDER_INFO("  [{}] PairedEmbeddings({}, start_scale={}, start_bias={})", i,
                                    kPairFormWords[static_cast<size_t>(settings.form)], settings.start_scale,
                                    settings.form == MatchingPairsForm::Sigmoid ? settings.start_bias : 0.0f);
                break;
            }

            case gui::NodeType::LinearAttention: {
                // Kernel self-attention over [batch, length, embed_dim] (TOFIX140 Group C).
                const auto param = [&](const char* key, const char* fallback) {
                    const auto it = layer_cfg.parameters.find(key);
                    return it == layer_cfg.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
                };
                const auto attention = ReadAttentionNodeConfiguration(layer_cfg.type, layer_cfg.parameters);
                const size_t embed_dim = static_cast<size_t>(attention.width);
                const size_t heads = static_cast<size_t>(attention.heads);
                const std::string feature_map = param("feature_map", "elu");
                const float eps = attention.eps;
                const std::string causal = param("causal", "false");
                const std::string bias = param("use_bias", "true");
                // The compiler's [length, width] sample, so a sequence fed
                // straight from the data (not after an Embedding) is read right.
                const auto& sample = layer_cfg.input_shape;
                if (sample.size() == 2) {
                    current_sequence_length = sample[0];
                    current_input_size = sample[1];
                }
                if (current_input_size > 0 && current_input_size != embed_dim) {
                    throw std::runtime_error("LinearAttention embed_dim does not match the incoming feature width");
                }
                if (feature_map != "elu" && feature_map != "relu") {
                    throw std::runtime_error("LinearAttention feature_map must be elu or relu");
                }
                add_length_reader(i, std::make_unique<LinearAttentionModule>(
                    embed_dim, heads,
                    feature_map == "relu" ? LinearAttentionModule::FeatureMap::Relu
                                          : LinearAttentionModule::FeatureMap::EluPlusOne,
                    eps, causal == "true" || causal == "1", bias != "false" && bias != "0"));
                bool next_is_sequence_layer = false;
                if (i + 1 < config.layers.size()) {
                    next_is_sequence_layer =
                        NextConsumerType(config, i) == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(NextConsumerType(config, i)) ||
                        NextConsumerType(config, i) == gui::NodeType::MultiHeadAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LinearAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LayerNorm ||
                        NextConsumerType(config, i) == gui::NodeType::TimeDistributed;
                }
                CYXWIZ_BUILDER_INFO("  [{}] LinearAttention(embed_dim={}, heads={}, feature_map={}, causal={}) - "
                                    "output [batch, {}, {}]",
                                    i, embed_dim, heads, feature_map, causal, current_sequence_length, embed_dim);
                current_input_size = next_is_sequence_layer ? embed_dim :
                    ValuesOfSteps(current_sequence_length, embed_dim, "LinearAttention");
                break;
            }

            case gui::NodeType::MultiHeadAttention: {
                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                const size_t embed_dim = current_input_size > 0
                    ? current_input_size
                    : transformer_configuration.model_width;
                if (transformer_configuration.model_width != embed_dim) {
                    throw std::runtime_error(
                        "MultiHeadAttention embed_dim does not match incoming "
                        "feature width");
                }
                if (embed_dim % transformer_configuration.num_heads != 0) {
                    throw std::runtime_error(
                        "MultiHeadAttention incoming feature width must be "
                        "divisible by num_heads");
                }

                add_length_reader(i, std::make_unique<MultiHeadAttentionModule>(
                    embed_dim,
                    transformer_configuration.num_heads,
                    transformer_configuration.dropout,
                    transformer_configuration.use_bias,
                    ToMultiHeadAttentionOptions(transformer_configuration)));

                bool next_is_sequence_layer = false;
                if (i + 1 < config.layers.size()) {
                    next_is_sequence_layer =
                        NextConsumerType(config, i) == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(NextConsumerType(config, i)) ||
                        NextConsumerType(config, i) == gui::NodeType::MultiHeadAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LinearAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LayerNorm ||
                        NextConsumerType(config, i) == gui::NodeType::TimeDistributed;
                }

                const auto downstream_features =
                    ValuesOfSteps(current_sequence_length, embed_dim, "MultiHeadAttention");
                CYXWIZ_BUILDER_INFO("  [{}] MultiHeadAttention(embed_dim={}, heads={}, "
                             "dropout={}) - self-attention output [batch, {}, {}]",
                             i, embed_dim, transformer_configuration.num_heads,
                             transformer_configuration.dropout,
                             current_sequence_length, embed_dim);
                current_input_size = next_is_sequence_layer
                    ? embed_dim
                    : downstream_features;
                break;
            }

            case gui::NodeType::PositionalEncoding: {
                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                const size_t d_model = current_input_size > 0
                    ? current_input_size
                    : transformer_configuration.model_width;
                if (transformer_configuration.model_width != d_model) {
                    throw std::runtime_error(
                        "PositionalEncoding d_model does not match incoming "
                        "feature width");
                }

                if (transformer_configuration.encoding_type == "learned") {
                    model.Add<LearnedPositionalEmbeddingModule>(
                        d_model, transformer_configuration.max_sequence_length);
                } else {
                    model.Add<PositionalEncodingModule>(
                        d_model, transformer_configuration.max_sequence_length);
                }
                CYXWIZ_BUILDER_INFO("  [{}] PositionalEncoding({}, d_model={}, max_len={}) - output "
                             "[batch, {}, {}]",
                             i, transformer_configuration.encoding_type, d_model,
                             transformer_configuration.max_sequence_length,
                             current_sequence_length, d_model);
                current_input_size = d_model;
                break;
            }

            case gui::NodeType::CyxTransformerDecoder:
            case gui::NodeType::TransformerDecoder: {
                current_input_size = SequenceInputFeatures(layer_cfg, current_input_size);
                const size_t d_model = current_input_size > 0
                    ? current_input_size
                    : transformer_configuration.model_width;
                if (transformer_configuration.model_width != d_model) {
                    throw std::runtime_error(
                        "TransformerDecoder d_model does not match incoming "
                        "feature width");
                }
                if (d_model % transformer_configuration.num_heads != 0) {
                    throw std::runtime_error(
                        "TransformerDecoder incoming feature width must be "
                        "divisible by num_heads");
                }

                model.Add<TransformerDecoderModule>(
                    d_model,
                    transformer_configuration.num_heads,
                    transformer_configuration.feedforward_width,
                    transformer_configuration.dropout,
                    transformer_configuration.norm_first,
                    transformer_configuration.ffn_dropout,
                    ToTransformerBlockOptions(transformer_configuration));

                bool next_is_transformer = false;
                if (i + 1 < config.layers.size()) {
                    next_is_transformer =
                        NextConsumerType(config, i) == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(NextConsumerType(config, i)) ||
                        NextConsumerType(config, i) == gui::NodeType::MultiHeadAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LinearAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LayerNorm ||
                        NextConsumerType(config, i) == gui::NodeType::TimeDistributed;
                }

                const auto downstream_features =
                    ValuesOfSteps(current_sequence_length, d_model, "TransformerDecoder");
                CYXWIZ_BUILDER_INFO("  [{}] {}(d_model={}, heads={}, "
                             "ff={}, dropout={}, repeat={}, step_signal={}) - output [batch, {}, {}]",
                             i, layer_cfg.type == gui::NodeType::CyxTransformerDecoder
                                 ? "CyxTransformerDecoder" : "TransformerDecoder",
                             d_model, transformer_configuration.num_heads,
                             transformer_configuration.feedforward_width,
                             transformer_configuration.dropout,
                             transformer_configuration.repeat,
                             transformer_configuration.step_signal,
                             current_sequence_length, d_model);
                current_input_size = next_is_transformer
                    ? d_model
                    : downstream_features;
                break;
            }

            case gui::NodeType::TimeDistributed: {
                size_t out_features = layer_cfg.units > 0
                    ? layer_cfg.units
                    : ParseSizeParam(layer_cfg, "units",
                                     ParseSizeParam(layer_cfg, "out_features",
                                                    config.output_size > 0 ? config.output_size : 64));
                if (out_features < 1) {
                    out_features = 1;
                }
                const auto tie_it = layer_cfg.parameters.find("tie_embedding");
                const bool tie = tie_it != layer_cfg.parameters.end() &&
                                 (tie_it->second == "true" || tie_it->second == "1" || tie_it->second == "True");
                if (tie) {
                    // Share the nearest upstream Embedding table (tofix112):
                    // logits = h E^T, no bias, one saved tensor.
                    if (!table_module) {
                        throw std::runtime_error(
                            "TimeDistributed tie_embedding=true needs an Embedding node earlier in the model");
                    }
                    if (table_width != current_input_size || table_rows != out_features) {
                        throw std::runtime_error(
                            "TimeDistributed tie_embedding=true needs input width = embedding_dim (" +
                            std::to_string(table_width) + ") and units = vocabulary size (" +
                            std::to_string(table_rows) + "); got " +
                            std::to_string(current_input_size) + " -> " + std::to_string(out_features));
                    }
                    // A walk dropped the Embedding, and this holds nothing of its own
                    if (walk) described = "TiedOutputProjection";
                    else model.Add<TiedOutputProjectionModule>(
                        dynamic_cast<EmbeddingModule&>(*model.GetModule(*table_module)), false);
                    CYXWIZ_BUILDER_INFO("  [{}] TiedOutputProjection({} -> {}) shares the Embedding table",
                                 i, current_input_size, out_features);
                    current_input_size = out_features;
                    break;
                }
                if (describe) described = "TimeDistributedDense";
                else model.Add<TimeDistributedDenseModule>(current_input_size,
                                                           out_features,
                                                           true);
                CYXWIZ_BUILDER_INFO("  [{}] TimeDistributedDense({} -> {}) - output "
                             "[batch, seq_len, {}]",
                             i, current_input_size, out_features,
                             out_features);
                current_input_size = out_features;
                break;
            }

            case gui::NodeType::ReLU: {
                model.Add<ReLUModule>();
                CYXWIZ_BUILDER_INFO("  [{}] ReLU", i);
                break;
            }

            case gui::NodeType::Sigmoid: {
                model.Add<SigmoidModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Sigmoid", i);
                break;
            }

            case gui::NodeType::Tanh: {
                model.Add<TanhModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Tanh", i);
                break;
            }

            case gui::NodeType::LeakyReLU: {
                const float slope =
                    dense_activation_configuration.negative_slope;
                model.Add<LeakyReLUModule>(slope);
                CYXWIZ_BUILDER_INFO("  [{}] LeakyReLU(slope={})", i, slope);
                break;
            }

            case gui::NodeType::ELU: {
                const float alpha = dense_activation_configuration.elu_alpha;
                model.Add<ELUModule>(alpha);
                CYXWIZ_BUILDER_INFO("  [{}] ELU(alpha={})", i, alpha);
                break;
            }

            case gui::NodeType::SELU: {
                model.Add<SELUModule>();
                CYXWIZ_BUILDER_INFO("  [{}] SELU", i);
                break;
            }

            case gui::NodeType::PReLU: {
                const auto prelu = ReadPReLUConfiguration(layer_cfg.parameters);
                if (!prelu.error.empty())
                    throw std::runtime_error("invalid layer configuration at index " + std::to_string(i) +
                                             ": " + prelu.error);
                const int slopes = prelu.slopes;
                const float init = prelu.initial;
                if (slopes > 1 && current_input_size != 0 && static_cast<size_t>(slopes) != current_input_size &&
                    !(spatial_head && spatial_head->Inside(i))) {
                    throw std::runtime_error("invalid layer configuration at index " + std::to_string(i) +
                                             ": PReLU has " + std::to_string(slopes) + " slopes but its input has " +
                                             std::to_string(current_input_size) + " features");
                }
                model.Add<PReLUModule>(slopes, init);
                CYXWIZ_BUILDER_INFO("  [{}] PReLU(slopes={}, init={})", i, slopes, init);
                break;
            }

            case gui::NodeType::GELU: {
                model.Add<GELUModule>();
                CYXWIZ_BUILDER_INFO("  [{}] GELU", i);
                break;
            }

            case gui::NodeType::Swish: {
                model.Add<SwishModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Swish", i);
                break;
            }

            case gui::NodeType::Mish: {
                model.Add<MishModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Mish", i);
                break;
            }

            case gui::NodeType::Hardswish: {
                model.Add<HardswishModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Hardswish", i);
                break;
            }

            case gui::NodeType::Hardsigmoid: {
                model.Add<HardsigmoidModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Hardsigmoid", i);
                break;
            }

            case gui::NodeType::ReLU6: {
                model.Add<ReLU6Module>();
                CYXWIZ_BUILDER_INFO("  [{}] ReLU6", i);
                break;
            }

            case gui::NodeType::Softmax: {
                model.Add<SoftmaxModule>();
                CYXWIZ_BUILDER_INFO("  [{}] Softmax", i);
                break;
            }

            case gui::NodeType::Dropout: {
                model.Add<DropoutModule>(
                    normalization_regularization_configuration.dropout_rate);
                CYXWIZ_BUILDER_INFO(
                    "  [{}] Dropout(p={})", i,
                    normalization_regularization_configuration.dropout_rate);
                break;
            }

            // The CNN stack (TOFIX140 A1): [H,W,C,N] modules, channels from
            // the spatial head's shape walk (the compiler's rule).
            case gui::NodeType::Conv2D:
            case gui::NodeType::DepthwiseConv2D:
            case gui::NodeType::MaxPool2D:
            case gui::NodeType::AvgPool2D:
            case gui::NodeType::ConvTranspose2D:
            case gui::NodeType::GroupNorm:
            case gui::NodeType::SqueezeExcitation:
            case gui::NodeType::InstanceNorm: {
                const auto squeeze_excitation = [&](size_t squeezed_channels) {
                    SqueezeExcitationBuild build;
                    try {
                        build.settings = spatial::ResolveSqueezeExcitation(squeezed_channels, layer_cfg.parameters);
                    } catch (const std::invalid_argument& error) {
                        throw std::runtime_error("invalid layer configuration at index " + std::to_string(i) + ": " +
                                                 error.what());
                    }
                    build.options.activation = build.settings.inner_activation == "hardswish" ? ActivationType::Hardswish
                                               : build.settings.inner_activation == "swish"   ? ActivationType::Swish
                                                                                              : ActivationType::ReLU;
                    build.options.gate =
                        build.settings.gate == "hardsigmoid" ? ActivationType::Hardsigmoid : ActivationType::Sigmoid;
                    build.options.use_bias = build.settings.use_bias;
                    CYXWIZ_BUILDER_INFO("  [{}] SqueezeExcitation(channels={}, squeeze={}, activation={}, gate={}, bias={})",
                                        i, squeezed_channels, build.settings.squeeze, build.settings.inner_activation,
                                        build.settings.gate, build.settings.use_bias);
                    return build;
                };
                // On a sequence's steps: each row's mean over its own steps.
                if (spatial::SqueezesSequenceSteps(layer_cfg.type, layer_cfg.input_shape)) {
                    const size_t step_channels = layer_cfg.input_shape[1];
                    const SqueezeExcitationBuild build = squeeze_excitation(step_channels);
                    add_length_reader(i, std::make_unique<SequenceSqueezeExcitationModule>(
                                             step_channels, build.settings.squeeze, build.options,
                                             SequenceTimeAxis::BatchFirst));
                    current_input_size = step_channels;
                    break;
                }
                if (!spatial_head || !spatial_head->Inside(i)) {
                    throw std::runtime_error(
                        "spatial layer at index " + std::to_string(i) +
                        " is outside the spatial head (Flatten before Dense)");
                }
                const auto& in_shape = spatial_head->layers[i].sample;
                if (in_shape.size() != 3) {
                    throw std::runtime_error(
                        "spatial layer at index " + std::to_string(i) +
                        " needs the model's input_shape [H,W,C] to know its channels");
                }
                const int channels = static_cast<int>(in_shape[2]);
                spatial::Geometry g;
                try {
                    g = spatial::ResolveGeometry(layer_cfg.type, layer_cfg.parameters, in_shape[2]);
                } catch (const std::invalid_argument& error) {
                    throw std::runtime_error("invalid layer configuration at index " +
                                             std::to_string(i) + ": " + error.what());
                }
                switch (layer_cfg.type) {
                    case gui::NodeType::Conv2D:
                        model.Add<Conv2DModule>(channels, g.channels_out, g.kernel, g.stride, g.padding, g.use_bias);
                        CYXWIZ_BUILDER_INFO("  [{}] Conv2D({} -> {}, k={}, s={}, p={})", i, channels,
                                            g.channels_out, g.kernel, g.stride, g.padding);
                        break;
                    case gui::NodeType::DepthwiseConv2D:
                        model.Add<DepthwiseConv2DModule>(channels, g.depth_multiplier, g.kernel, g.stride,
                                                         g.padding, g.use_bias);
                        CYXWIZ_BUILDER_INFO("  [{}] DepthwiseConv2D({} x {}, k={}, s={}, p={})", i, channels,
                                            g.depth_multiplier, g.kernel, g.stride, g.padding);
                        break;
                    case gui::NodeType::MaxPool2D:
                        model.Add<MaxPool2DModule>(g.kernel, g.stride, g.padding);
                        CYXWIZ_BUILDER_INFO("  [{}] MaxPool2D(pool={}, s={}, p={})", i, g.kernel, g.stride, g.padding);
                        break;
                    case gui::NodeType::AvgPool2D:
                        model.Add<AvgPool2DModule>(g.kernel, g.stride, g.padding);
                        CYXWIZ_BUILDER_INFO("  [{}] AvgPool2D(pool={}, s={}, p={})", i, g.kernel, g.stride, g.padding);
                        break;
                    case gui::NodeType::ConvTranspose2D:
                        model.Add<ConvTranspose2DModule>(channels, g.channels_out, g.kernel, g.stride, g.padding,
                                                         g.output_padding, g.use_bias);
                        CYXWIZ_BUILDER_INFO("  [{}] ConvTranspose2D({} -> {}, k={}, s={}, p={}, op={})", i, channels,
                                            g.channels_out, g.kernel, g.stride, g.padding, g.output_padding);
                        break;
                    case gui::NodeType::GroupNorm: {
                        const float eps = ParseFloatParam(layer_cfg, "eps", 1e-5f);
                        const bool affine = ParseBoolParam(layer_cfg, "affine", true);
                        model.Add<GroupNormModule>(g.groups, channels, eps, affine);
                        CYXWIZ_BUILDER_INFO("  [{}] GroupNorm(groups={}, channels={})", i, g.groups, channels);
                        break;
                    }
                    case gui::NodeType::InstanceNorm: {
                        const float eps = ParseFloatParam(layer_cfg, "eps", 1e-5f);
                        const bool affine = ParseBoolParam(layer_cfg, "affine", false);
                        model.Add<InstanceNorm2DModule>(channels, eps, affine);
                        CYXWIZ_BUILDER_INFO("  [{}] InstanceNorm2D(channels={})", i, channels);
                        break;
                    }
                    case gui::NodeType::SqueezeExcitation: {
                        const SqueezeExcitationBuild build = squeeze_excitation(static_cast<size_t>(channels));
                        model.Add<SqueezeExcitationModule>(static_cast<size_t>(channels), build.settings.squeeze,
                                                           build.options);
                        break;
                    }
                    default:
                        break;
                }
                break;
            }

            case gui::NodeType::Upsample:
            case gui::NodeType::PixelShuffle: {
                UpsamplingConfiguration resolved;
                if (const auto reason = ResolveUpsamplingConfiguration(
                        layer_cfg.type, layer_cfg.parameters, resolved,
                        layer_cfg.scale_factor, layer_cfg.upsample_mode)) {
                    throw std::runtime_error("invalid upsampling configuration at index " +
                                             std::to_string(i) + ": " + *reason);
                }
                // Direct construction consumes semantic [H,W,C,N] tensors.
                // Studio remains gated until ingress/head layout is integrated.
                if (layer_cfg.type == gui::NodeType::Upsample) {
                    model.Add<Upsample2DModule>(resolved.factor,
                        resolved.mode == 0 ? UpsampleMode::Nearest : UpsampleMode::Bilinear);
                } else {
                    model.Add<PixelShuffleModule>(resolved.factor);
                }
                CYXWIZ_BUILDER_INFO("  [{}] {} (semantic [H,W,C,N])", i,
                             model.GetModule(model.Size() - 1)->GetName());
                break;
            }

            // The sequence section (TOFIX140): Conv1D on [L,C,N], opened on
            // the input rows or after an Embedding (sequence_conv_section.h).
            // Adaptive Avg Pool: [H,W,C,N] -> [s,s,C,N] (torch AdaptiveAvgPool2d).
            case gui::NodeType::AdaptiveAvgPool: {
                if (!spatial_head || !spatial_head->Inside(i)) {
                    throw std::runtime_error("Adaptive Avg Pool at index " + std::to_string(i) +
                                             " is outside the spatial section (Flatten before Dense)");
                }
                const int size = spatial::AdaptiveOutputSize(layer_cfg.parameters);
                model.Add<AdaptiveAvgPool2DModule>(size, size);
                CYXWIZ_BUILDER_INFO("  [{}] AdaptiveAvgPool2D -> [{}, {}, C]", i, size, size);
                break;
            }

            // Conv3D on [D,H,W,C] volume rows (TOFIX140 Group C): the
            // compiler's shape walk gives the sample; rows stay rows, so the
            // Flatten that ends the section is a plain one.
            case gui::NodeType::Conv3D: {
                const auto& in_shape = layer_cfg.input_shape;
                if (in_shape.size() != 4) {
                    throw std::runtime_error("Conv3D at index " + std::to_string(i) +
                                             " needs its [D, H, W, C] input sample");
                }
                spatial::Geometry g;
                try {
                    g = spatial::ResolveGeometry(layer_cfg.type, layer_cfg.parameters, in_shape[3]);
                } catch (const std::invalid_argument& error) {
                    throw std::runtime_error("invalid layer configuration at index " + std::to_string(i) + ": " +
                                             error.what());
                }
                auto conv = std::make_unique<Conv3DModule>(in_shape[0], in_shape[1], in_shape[2], in_shape[3],
                                                           static_cast<size_t>(g.channels_out), g.kernel,
                                                           g.stride, g.padding, g.use_bias);
                const auto out_shape = conv->OutputSample();
                if (out_shape != layer_cfg.output_shape) {
                    throw std::runtime_error("Conv3D at index " + std::to_string(i) +
                                             ": the backend's output sample differs from the compiled shape");
                }
                model.AddModule(std::move(conv));
                current_input_size = out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3];
                CYXWIZ_BUILDER_INFO("  [{}] Conv3D({} -> {}, k={}, s={}, p={}) [{}x{}x{}] -> [{}x{}x{}]", i,
                                    in_shape[3], g.channels_out, g.kernel, g.stride, g.padding, in_shape[0],
                                    in_shape[1], in_shape[2], out_shape[0], out_shape[1], out_shape[2]);
                break;
            }

            case gui::NodeType::Conv1D: {
                const std::vector<size_t> in_shape = sequence_sample(i);
                if (in_shape.size() != 2) {
                    throw std::runtime_error(
                        "Conv1D at index " + std::to_string(i) +
                        " needs its [L, C] input sample (the input rows' length is not known yet)");
                }
                if (sequence_section && i == sequence_section->open_index) {
                    if (sequence_section->from_rows) {
                        model.Add<SequenceRowsModule>(in_shape[0], in_shape[1]);
                    } else {
                        model.Add<SequenceChannelsLastModule>();
                    }
                }
                const auto g = spatial::ResolveGeometry(layer_cfg.type, layer_cfg.parameters, in_shape[1]);
                add_length_reader(i, std::make_unique<Conv1DModule>(static_cast<int>(in_shape[1]), g.channels_out,
                                                                    g.kernel, g.stride, g.padding, g.dilation,
                                                                    g.use_bias, g.groups, sequence_axis));
                CYXWIZ_BUILDER_INFO("  [{}] Conv1D({} -> {}, k={}, s={}, p={}, d={}, groups={}) on [L={}, C={}]", i,
                                    in_shape[1], g.channels_out, g.kernel, g.stride, g.padding, g.dilation, g.groups,
                                    in_shape[0], in_shape[1]);
                break;
            }

            // Max / Avg Pool 1D (torch MaxPool1d / AvgPool1d): they read the
            // rows' lengths through the windows before them, as Conv1D does.
            case gui::NodeType::MaxPool1D:
            case gui::NodeType::AvgPool1D: {
                const auto g = spatial::ResolveGeometry(layer_cfg.type, layer_cfg.parameters, 0);
                const bool max = layer_cfg.type == gui::NodeType::MaxPool1D;
                if (max)
                    add_length_reader(i, std::make_unique<MaxPool1DModule>(g.kernel, g.stride, g.padding, sequence_axis));
                else
                    add_length_reader(i, std::make_unique<AvgPool1DModule>(g.kernel, g.stride, g.padding, sequence_axis));
                CYXWIZ_BUILDER_INFO("  [{}] {}(pool={}, s={}, p={})", i, max ? "MaxPool1D" : "AvgPool1D", g.kernel,
                                    g.stride, g.padding);
                break;
            }

            case gui::NodeType::Flatten: {
                if (sequence_section && sequence_section->close_index == i) {
                    model.Add<SequenceFlattenModule>();
                    current_input_size = sequence_section->features;
                    CYXWIZ_BUILDER_INFO("  [{}] SequenceFlatten [L,C,N] -> [N,{}]", i, current_input_size);
                } else if (BuildsSequenceStepsFlatten(config, i)) {
                    add_length_reader(i, std::make_unique<SequenceStepsFlattenModule>());
                    if (layer_cfg.output_shape.size() == 1) current_input_size = layer_cfg.output_shape[0];
                    CYXWIZ_BUILDER_INFO("  [{}] SequenceFlatten [N,L,C] -> [N,{}]", i, current_input_size);
                } else if (spatial_head && spatial_head->Ends(i)) {
                    model.Add<SpatialFlattenModule>(spatial_head->layers[i].sample);
                    current_input_size = spatial_head->layers[i].features;
                    CYXWIZ_BUILDER_INFO("  [{}] SpatialFlatten [H,W,C,N] -> [N,{}]",
                                 i, current_input_size);
                } else {
                    model.Add<FlattenModule>(1);
                    // The layer after it reads the whole flattened sample, as
                    // the compiler resolved it: a transformer block followed
                    // by Layer Norm had left the width at one token's
                    // (Decoder -> Layer Norm -> Flatten -> Dense was built
                    // for 64 inputs and fed 16 x 64).
                    // Only from a shape the compiler knew: with no input shape
                    // (an extension node that declares none) its product is 1,
                    // and the running width is the better one.
                    const bool known = !layer_cfg.input_shape.empty() &&
                                       std::all_of(layer_cfg.input_shape.begin(), layer_cfg.input_shape.end(),
                                                   [](size_t d) { return d > 0; });
                    if (known && layer_cfg.output_shape.size() == 1 && layer_cfg.output_shape[0] > 0)
                        current_input_size = layer_cfg.output_shape[0];
                    CYXWIZ_BUILDER_INFO("  [{}] Flatten -> [N,{}]", i, current_input_size);
                }
                break;
            }

            case gui::NodeType::Reshape:
            case gui::NodeType::View:
            case gui::NodeType::Squeeze:
            case gui::NodeType::Unsqueeze: {
                if (layer_cfg.output_shape.empty()) {
                    spdlog::error("  [{}] shape op missing resolved output_shape", i);
                    break;
                }
                model.Add<ReshapeModule>(layer_cfg.output_shape);
                // A selected step squeezed from [1, features] to [features]
                // replaces the encoder's running width (all steps combined).
                if (layer_cfg.output_shape.size() == 1 && layer_cfg.output_shape[0] > 0)
                    current_input_size = layer_cfg.output_shape[0];
                // A [sequence, features] result: the sequence layers after it
                // size their outputs from its length (SequenceInputFeatures
                // gives them its width).
                if (layer_cfg.output_shape.size() == 2 && layer_cfg.output_shape[0] > 0)
                    current_sequence_length = layer_cfg.output_shape[0];
                CYXWIZ_BUILDER_INFO("  [{}] ShapeOp({} dims)", i, layer_cfg.output_shape.size());
                break;
            }

            case gui::NodeType::Permute: {
                if (layer_cfg.dims.empty()) {
                    spdlog::error("  [{}] Permute missing normalized dims", i);
                    break;
                }
                model.Add<PermuteModule>(layer_cfg.dims);
                CYXWIZ_BUILDER_INFO("  [{}] Permute({} dims)", i, layer_cfg.dims.size());
                break;
            }

            case gui::NodeType::TensorBroadcastTo: {
                if (layer_cfg.output_shape.empty()) {
                    spdlog::error("  [{}] TensorBroadcastTo missing resolved output_shape", i);
                    break;
                }
                model.Add<TensorShapeModule>(TensorShapeOp::BroadcastTo, layer_cfg.output_shape);
                CYXWIZ_BUILDER_INFO("  [{}] TensorBroadcastTo({} dims)", i, layer_cfg.output_shape.size());
                break;
            }

            case gui::NodeType::TensorExpand: {
                if (layer_cfg.output_shape.empty()) {
                    spdlog::error("  [{}] TensorExpand missing resolved output_shape", i);
                    break;
                }
                model.Add<TensorShapeModule>(TensorShapeOp::Expand, layer_cfg.output_shape);
                CYXWIZ_BUILDER_INFO("  [{}] TensorExpand({} dims)", i, layer_cfg.output_shape.size());
                break;
            }

            case gui::NodeType::TensorIndexSelect: {
                auto selection = ResolveTensorIndexSelection(layer_cfg.parameters, layer_cfg.input_shape);
                const size_t count = selection.indices.size();
                if (layer_cfg.input_shape.size() == 1) current_input_size = count;
                model.Add<TensorShapeModule>(TensorShapeOp::IndexSelect,
                                             std::vector<size_t>{},
                                             selection.dim,
                                             std::move(selection.indices));
                CYXWIZ_BUILDER_INFO("  [{}] TensorIndexSelect(dim={}, indices={})",
                             i, selection.dim, count);
                break;
            }

            case gui::NodeType::TensorAbs: {
                model.Add<TensorUnaryModule>(TensorUnaryOp::Abs);
                CYXWIZ_BUILDER_INFO("  [{}] TensorAbs", i);
                break;
            }

            case gui::NodeType::TensorExp: {
                model.Add<TensorUnaryModule>(TensorUnaryOp::Exp);
                CYXWIZ_BUILDER_INFO("  [{}] TensorExp", i);
                break;
            }

            case gui::NodeType::TensorLog: {
                model.Add<TensorUnaryModule>(TensorUnaryOp::Log);
                CYXWIZ_BUILDER_INFO("  [{}] TensorLog", i);
                break;
            }

            case gui::NodeType::TensorSqrt: {
                model.Add<TensorUnaryModule>(TensorUnaryOp::Sqrt);
                CYXWIZ_BUILDER_INFO("  [{}] TensorSqrt", i);
                break;
            }

            case gui::NodeType::TensorSign: {
                model.Add<TensorUnaryModule>(TensorUnaryOp::Sign);
                CYXWIZ_BUILDER_INFO("  [{}] TensorSign", i);
                break;
            }

            case gui::NodeType::TensorPow: {
                const float exponent = ParseFloatParam(layer_cfg, "exponent", 2.0f);
                model.Add<TensorUnaryModule>(TensorUnaryOp::Pow, exponent);
                CYXWIZ_BUILDER_INFO("  [{}] TensorPow(exponent={})", i, exponent);
                break;
            }

            case gui::NodeType::TensorClip: {
                const float min_val = ParseFloatParam(layer_cfg, "min", 0.0f);
                const float max_val = ParseFloatParam(layer_cfg, "max", 1.0f);
                model.Add<TensorUnaryModule>(TensorUnaryOp::Clip, min_val, max_val);
                CYXWIZ_BUILDER_INFO("  [{}] TensorClip(min={}, max={})", i, min_val, max_val);
                break;
            }

            case gui::NodeType::TensorCompare: {
                const TensorMaskOp op = ParseTensorMaskOp(layer_cfg);
                const float scalar = ParseFloatParam(layer_cfg, "scalar", 0.0f);
                model.Add<TensorMaskModule>(op, scalar);
                CYXWIZ_BUILDER_INFO("  [{}] TensorCompare(scalar={})", i, scalar);
                break;
            }

            case gui::NodeType::TensorLogicalMask: {
                model.Add<TensorMaskModule>(TensorMaskOp::LogicalNot);
                CYXWIZ_BUILDER_INFO("  [{}] TensorLogicalMask(op=not)", i);
                break;
            }

            case gui::NodeType::TensorSum: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Sum, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorSum(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorMean: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Mean, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorMean(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorMax: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Max, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorMax(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorMin: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Min, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorMin(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorProd: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Prod, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorProd(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorVar: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Var, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorVar(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::TensorStd: {
                const int dim = static_cast<int>(ParseFloatParam(layer_cfg, "dim", -1.0f));
                const bool keepdim = ParseBoolParam(layer_cfg, "keepdim", false);
                model.Add<TensorReductionModule>(TensorReductionOp::Std, dim, keepdim);
                CYXWIZ_BUILDER_INFO("  [{}] TensorStd(dim={}, keepdim={})", i, dim, keepdim);
                break;
            }

            case gui::NodeType::BatchNorm: {
                // On a Conv1D's steps (TOFIX251 251.10d) it normalises
                // each channel over the rows' real steps (torch
                // BatchNorm1d on [N,C,L], the padding left out), reading the
                // lengths through the windows before it.
                if (BuildsSequenceBatchNorm(config, i)) {
                    const std::vector<size_t> in_shape = sequence_sample(i);
                    if (in_shape.size() != 2) {
                        throw std::runtime_error("BatchNorm at index " + std::to_string(i) +
                                                 " needs its [L, C] input sample (the input rows' length is not "
                                                 "known yet)");
                    }
                    const int channels = static_cast<int>(in_shape[1]);
                    add_length_reader(i, std::make_unique<SequenceBatchNormModule>(
                        channels, normalization_regularization_configuration.epsilon,
                        normalization_regularization_configuration.momentum, sequence_axis));
                    CYXWIZ_BUILDER_INFO("  [{}] SequenceBatchNorm(channels={}, eps={}, momentum={}) on [L={}, C={}]",
                                        i, channels, normalization_regularization_configuration.epsilon,
                                        normalization_regularization_configuration.momentum, in_shape[0], channels);
                    break;
                }
                // Before Flatten / a global pool it normalises each channel of
                // [H,W,C,N] (torch BatchNorm2d); after it, each feature (BatchNorm1d).
                if (spatial_head && spatial_head->Inside(i)) {
                    const auto& in_shape = spatial_head->layers[i].sample;
                    if (in_shape.size() != 3) {
                        throw std::runtime_error(
                            "BatchNorm at index " + std::to_string(i) +
                            " needs the model's input_shape [H,W,C] to know its channels");
                    }
                    const int channels = static_cast<int>(in_shape[2]);
                    model.Add<BatchNorm2DModule>(channels, normalization_regularization_configuration.epsilon,
                                                 normalization_regularization_configuration.momentum);
                    CYXWIZ_BUILDER_INFO("  [{}] BatchNorm2D(channels={}, eps={}, momentum={})", i, channels,
                                        normalization_regularization_configuration.epsilon,
                                        normalization_regularization_configuration.momentum);
                    break;
                }
                model.Add<BatchNormModule>(
                    current_input_size,
                    normalization_regularization_configuration.epsilon,
                    normalization_regularization_configuration.momentum);
                CYXWIZ_BUILDER_INFO(
                    "  [{}] BatchNorm(features={}, eps={}, momentum={})", i,
                    current_input_size,
                    normalization_regularization_configuration.epsilon,
                    normalization_regularization_configuration.momentum);
                break;
            }

            case gui::NodeType::LayerNorm: {
                std::vector<int> normalized_shape =
                    normalization_regularization_configuration.normalized_shape;
                if (normalization_regularization_configuration
                        .automatic_normalized_shape) {
                    normalized_shape.push_back(
                        static_cast<int>(current_input_size > 0
                                             ? current_input_size
                                             : 1));
                }
                const bool rms_norm = normalization_regularization_configuration.rms_norm;
                if (rms_norm) {
                    model.Add<RMSNormModule>(
                        normalized_shape,
                        normalization_regularization_configuration.epsilon,
                        normalization_regularization_configuration
                            .elementwise_affine);
                } else {
                    model.Add<LayerNormModule>(
                        normalized_shape,
                        normalization_regularization_configuration.epsilon,
                        normalization_regularization_configuration
                            .elementwise_affine);
                }
                CYXWIZ_BUILDER_INFO("  [{}] {}(normalized_shape={}, eps={}, affine={})",
                             i, rms_norm ? "RMSNorm" : "LayerNorm", normalized_shape.front(),
                             normalization_regularization_configuration.epsilon,
                             normalization_regularization_configuration
                                 .elementwise_affine);
                bool next_is_sequence_layer = false;
                if (i + 1 < config.layers.size()) {
                    next_is_sequence_layer =
                        NextConsumerType(config, i) == gui::NodeType::TransformerEncoder ||
                        gui::IsDecoderBlockNode(NextConsumerType(config, i)) ||
                        NextConsumerType(config, i) == gui::NodeType::MultiHeadAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LinearAttention ||
                        NextConsumerType(config, i) == gui::NodeType::LayerNorm ||
                        NextConsumerType(config, i) == gui::NodeType::TimeDistributed;
                }
                if (config.preprocessing_domain == PreprocessingDomain::Text &&
                    !next_is_sequence_layer) {
                    current_input_size = ValuesOfSteps(current_sequence_length, current_input_size, "LayerNorm");
                }
                break;
            }

            case gui::NodeType::Output:
            case gui::NodeType::SequenceTagOutput: {
                // Output node is just a marker, not an actual layer
                // The actual output transformation is done by the preceding Dense layer
                CYXWIZ_BUILDER_INFO("  [{}] Output (marker, no layer added)", i);
                break;
            }

            // Skip non-layer nodes (preprocessing, loss functions, optimizers)
            case gui::NodeType::DataLoader:
            case gui::NodeType::DataSplit:
            case gui::NodeType::Normalize:
            case gui::NodeType::OneHotEncode:
            // Loss functions
            case gui::NodeType::MSELoss:
            case gui::NodeType::CrossEntropyLoss:
            case gui::NodeType::FocalLoss:
            case gui::NodeType::BCELoss:
            case gui::NodeType::BCEWithLogits:
            case gui::NodeType::L1Loss:
            case gui::NodeType::SmoothL1Loss:
            case gui::NodeType::HuberLoss:
            case gui::NodeType::NLLLoss:
            case gui::NodeType::SoftDiceLoss:
            case gui::NodeType::TverskyLoss:
            case gui::NodeType::JaccardLoss:
            case gui::NodeType::PreferencePairLoss:
            case gui::NodeType::CoxLoss:
            case gui::NodeType::SISDRLoss:
            case gui::NodeType::MultiResolutionStftLoss:
            case gui::NodeType::AngularMarginLoss:
            case gui::NodeType::MatchingPairsLoss:
            // Optimizers
            case gui::NodeType::SGD:
            case gui::NodeType::Adam:
            case gui::NodeType::AdamW:
                // These are not layers in the sequential model
                break;

            // A global pool ends the spatial or sequence section like Flatten:
            // one value per channel, [N,C] rows (torch adaptive_avg/max_pool + flatten).
            // Over a sequence's steps it pools each row's own steps
            // (sequence_pool_layers.h); Global Avg Pool's mean + std
            // statistics give [N,2C].
            case gui::NodeType::GlobalAvgPool:
            case gui::NodeType::GlobalMaxPool: {
                const bool average = layer_cfg.type == gui::NodeType::GlobalAvgPool;
                const SequencePoolStatistic statistic = GlobalPoolStatistic(layer_cfg.type, layer_cfg.parameters);
                const size_t widths = statistic == SequencePoolStatistic::MeanStd ? 2 : 1;
                if (sequence_section && sequence_section->close_index == i) {
                    // The Conv1D section's [L,C,N]: each row's steps after the
                    // section's windows when the batch carries lengths.
                    add_length_reader(i, std::make_unique<SequencePoolModule>(statistic, SequenceTimeAxis::TimeFirst,
                                                                              kSequencePoolStdEpsilon));
                    current_input_size = sequence_section->features;
                } else if (PoolsSequenceSteps(config, i)) {
                    add_length_reader(i, std::make_unique<SequencePoolModule>(statistic, SequenceTimeAxis::BatchFirst,
                                                                              kSequencePoolStdEpsilon));
                    current_input_size =
                        widths * (layer_cfg.input_shape.empty() ? current_input_size : layer_cfg.input_shape.back());
                } else if (spatial_head && spatial_head->Ends(i) && widths == 1) {
                    if (average) {
                        model.Add<GlobalAvgPool2DModule>();
                    } else {
                        model.Add<GlobalMaxPool2DModule>();
                    }
                    current_input_size = spatial_head->layers[i].features;
                } else {
                    throw std::runtime_error(
                        std::string(average ? "Global Avg Pool" : "Global Max Pool") + " at index " +
                        std::to_string(i) + " needs an [H,W,C] or [L,C] sample or a sequence's steps before it" +
                        (widths == 2 ? " (mean + std: a sequence's steps or a Conv1D's output)" : ""));
                }
                CYXWIZ_BUILDER_INFO("  [{}] {} -> [N,{}]", i,
                                    model.GetModule(model.Size() - 1)->GetName(), current_input_size);
                break;
            }

            // Attentive statistics pooling (TOFIX251 251.21e): each channel's
            // mean and std over the row's own steps, weighed by its attention.
            case gui::NodeType::AttentivePool: {
                const AttentivePoolSettings settings = ResolveAttentivePool(layer_cfg.parameters);
                const size_t channels = SequenceInputFeatures(layer_cfg, current_input_size);
                add_length_reader(i, std::make_unique<AttentivePoolModule>(
                                         channels, settings.attention_size, settings.context,
                                         SequenceTimeAxis::BatchFirst, kSequencePoolStdEpsilon));
                current_input_size = 2 * channels;
                CYXWIZ_BUILDER_INFO("  [{}] AttentivePool(channels={}, attention={}, context={}) -> [N,{}]", i, channels,
                                    settings.attention_size, settings.context, current_input_size);
                break;
            }

            // The classes are the compile's: counted from the Train part, or typed.
            case gui::NodeType::CosineDense: {
                const CosineDenseSettings settings = ResolveCosineDense(layer_cfg.parameters);
                if (layer_cfg.units < 1)
                    throw std::runtime_error("Cosine Dense at index " + std::to_string(i) +
                                             " has no number of classes: the Train classes are not counted yet");
                const size_t classes = static_cast<size_t>(layer_cfg.units);
                if (describe) described = "CosineDense";
                else model.Add<CosineDenseModule>(current_input_size, classes, settings.scale);
                CYXWIZ_BUILDER_INFO("  [{}] CosineDense({} -> {}, scale={})", i, current_input_size, classes,
                                    settings.scale);
                current_input_size = classes;
                break;
            }

            case gui::NodeType::PluginCustom: {
                // An extension node (TOFIX125): its factory builds the module,
                // wrapped so its shapes are checked and errors name the node.
                auto& registry = ExtensionNodeRegistry::Instance();
                const auto factory = registry.TensorFactory(layer_cfg.extension_type_id);
                if (!factory) {
                    throw std::runtime_error(
                        "extension node '" + layer_cfg.name + "' (" + layer_cfg.extension_type_id +
                        ") is not installed or cannot train");
                }
                std::string error;
                std::unique_ptr<Module> module;
                try {
                    module = factory->CreateModule(layer_cfg.input_shape, layer_cfg.parameters, error);
                } catch (const std::exception& e) {
                    error = e.what();
                }
                if (!module) {
                    throw std::runtime_error(
                        "extension node '" + layer_cfg.name + "' (" + layer_cfg.extension_type_id +
                        ") could not create its module" + (error.empty() ? std::string() : ": " + error));
                }
                model.AddModule(std::make_unique<GuardedExtensionModule>(
                    std::move(module), layer_cfg.name, layer_cfg.extension_type_id,
                    layer_cfg.output_shape, registry.ProviderLease(layer_cfg.extension_type_id)));
                CYXWIZ_BUILDER_INFO("  [{}] Extension {} ({} -> {})", i, layer_cfg.extension_type_id,
                                    FormatTensorShape(layer_cfg.input_shape), FormatTensorShape(layer_cfg.output_shape));
                // A node that changes the width tells the next layer.
                if (!layer_cfg.output_shape.empty() && layer_cfg.output_shape != layer_cfg.input_shape) {
                    current_input_size = layer_cfg.output_shape.back();
                }
                break;
            }

            // A layer this builder has no module for: building without it
            // would key every later layer's weights to the wrong layer.
            default:
                throw std::runtime_error("layer '" + layer_cfg.name + "' (node type " +
                                         std::to_string(static_cast<int>(layer_cfg.type)) +
                                         ") has no model module: the model cannot be built without it");
        }

        // The node's Frozen setting: its modules keep their weights while the
        // rest trains; a BatchNorm also keeps its running statistics unless
        // the node says to keep updating them.
        if (ParseBoolParam(layer_cfg, frozen::kFrozen, false)) {
            const bool keep_statistics =
                ParseStringParam(layer_cfg, frozen::kStatistics, frozen::kStatisticsKeep) != frozen::kStatisticsUpdate;
            size_t frozen_modules = 0;
            for (size_t module_index = module_count_before; module_index < model.Size(); ++module_index) {
                Module* module = model.GetModule(module_index);
                if (!module || !module->HasParameters()) continue;
                module->SetTrainable(false);
                ++frozen_modules;
                if (auto* norm = dynamic_cast<BatchNormModule*>(module)) norm->SetKeepStatisticsWhenFrozen(keep_statistics);
                if (auto* norm = dynamic_cast<BatchNorm2DModule*>(module)) norm->SetKeepStatisticsWhenFrozen(keep_statistics);
                if (auto* norm = dynamic_cast<SequenceBatchNormModule*>(module))
                    norm->SetKeepStatisticsWhenFrozen(keep_statistics);
            }
            if (frozen_modules) CYXWIZ_BUILDER_INFO("  [{}] {} is frozen", i, layer_cfg.name);
        }

        if (provenance) {
            const size_t module_count_after = model.Size();
            if (module_count_after == module_count_before) {
                provenance->push_back({
                    i,
                    described.empty() ? std::nullopt : std::optional<size_t>(dropped_modules),
                    layer_cfg.node_id,
                    layer_cfg.name,
                    layer_cfg.type,
                    described,
                    layer_cfg.input_shape,
                    layer_cfg.output_shape,
                    layer_cfg.parameters,
                });
            } else {
                for (size_t module_index = module_count_before;
                     module_index < module_count_after;
                     ++module_index) {
                    Module* module = model.GetModule(module_index);
                    provenance->push_back({
                        i,
                        dropped_modules + module_index,
                        layer_cfg.node_id,
                        layer_cfg.name,
                        layer_cfg.type,
                        module ? module->GetName() : std::string{},
                        layer_cfg.input_shape,
                        layer_cfg.output_shape,
                        layer_cfg.parameters,
                    });
                }
            }
        }

        if (walk) {
            walk->visit(model, *provenance);
            dropped_modules += described.empty() ? model.Size() : 1;
            for (const auto& [name, tensor] : model.GetParameters()) dropped_bytes += tensor.NumBytes();
            model = SequentialModel{};
            provenance->clear();
            // ArrayFire keeps freed buffers, one set for each size: layers of
            // different sizes would add up to the model again.
            if (dropped_bytes >= kWalkKeepsBytes) {
                af::sync();
                af::deviceGC();
                dropped_bytes = 0;
            }
        }
    }

    if (walk) return true;

    if (model.Size() == 0) {
        spdlog::error("TrainingExecutor: No layers were added to the model!");
        return false;
    }

    // Print model summary (the backend logs it; skipped inside a
    // QuietModelBuildScope like the rest of the build log).
    if (!g_quiet_build_log) model.Summary();

    return true;
}

ResolvedOptimizerConfiguration ResolveOptimizerConfigurationImpl(
    const TrainingConfiguration& config) {
    ResolvedOptimizerConfiguration out;
    out.optimizer_type = config.optimizer_type;
    out.optimizer_name = config.GetOptimizerName();
    if (const auto type = DenseOptimizerType(config.optimizer_type))
        out.dense_options = ResolveDenseOptions(*type, config.learning_rate, config.dense_options);
    out.learning_rate = config.learning_rate;

    switch (config.optimizer_type) {
        case gui::NodeType::SGD:
            out.momentum = config.momentum;
            out.weight_decay = config.weight_decay;
            out.nesterov = config.nesterov;
            break;
        case gui::NodeType::Adam:
        case gui::NodeType::NAdam:
            out.beta1 = config.beta1;
            out.beta2 = config.beta2;
            out.epsilon = config.epsilon;
            break;
        case gui::NodeType::Adadelta:
            out.adadelta_rho = config.adadelta_rho;
            out.epsilon = config.epsilon;
            break;
        case gui::NodeType::LAMB:
        case gui::NodeType::AdamW:
            out.beta1 = config.beta1;
            out.beta2 = config.beta2;
            out.epsilon = config.epsilon;
            out.weight_decay = config.weight_decay;
            break;
        case gui::NodeType::RMSprop:
            out.rmsprop_alpha = config.rmsprop_alpha;
            out.epsilon = config.epsilon;
            out.momentum = config.momentum;
            break;
        case gui::NodeType::Adagrad:
            out.epsilon = config.epsilon;
            break;
        default:
            break;
    }
    return out;
}

std::unique_ptr<Optimizer> BuildOptimizerFromConfigImpl(
    const TrainingConfiguration& config) {
    const ResolvedOptimizerConfiguration resolved =
        ResolveOptimizerConfigurationImpl(config);
    if (const auto type = DenseOptimizerType(config.optimizer_type))
        return std::make_unique<DenseOptimizer>(*type, resolved.learning_rate, resolved.dense_options);

    switch (config.optimizer_type) {
        case gui::NodeType::SGD:
            return std::make_unique<SGDOptimizer>(
                resolved.learning_rate, resolved.momentum.value(),
                resolved.weight_decay.value(), resolved.nesterov.value());
        case gui::NodeType::Adam:
            return std::make_unique<AdamOptimizer>(
                resolved.learning_rate, resolved.beta1.value(),
                resolved.beta2.value(), resolved.epsilon.value());
        case gui::NodeType::AdamW:
            return std::make_unique<AdamWOptimizer>(
                resolved.learning_rate, resolved.beta1.value(),
                resolved.beta2.value(), resolved.epsilon.value(),
                resolved.weight_decay.value());
        case gui::NodeType::RMSprop:
            return std::make_unique<RMSpropOptimizer>(
                resolved.learning_rate, resolved.rmsprop_alpha.value(),
                resolved.epsilon.value(), resolved.momentum.value());
        case gui::NodeType::Adagrad:
            return std::make_unique<AdaGradOptimizer>(
                resolved.learning_rate, resolved.epsilon.value());
        case gui::NodeType::Adadelta: {
            auto opt = std::make_unique<AdadeltaOptimizer>(resolved.adadelta_rho.value(), resolved.epsilon.value());
            opt->SetLearningRate(resolved.learning_rate);
            return opt;
        }
        case gui::NodeType::LAMB:
            return std::make_unique<LAMBOptimizer>(
                resolved.learning_rate, resolved.beta1.value(), resolved.beta2.value(),
                resolved.epsilon.value(), resolved.weight_decay.value());
        case gui::NodeType::NAdam:
            return std::make_unique<NAdamOptimizer>(
                resolved.learning_rate, resolved.beta1.value(),
                resolved.beta2.value(), resolved.epsilon.value());
        default:
            return CreateOptimizer(config.GetOptimizerType(),
                                   resolved.learning_rate);
    }
}

// The loss's ignore_index: a token-tagging or causal-LM run's label policy
// holds the run's one value (its batcher filled the padded targets with it,
// TOFIX242 2.4f); other runs take RunIgnoreIndex.
int LossIgnoreIndex(const TrainingConfiguration& config, const LabelPolicy* labels) {
    if (labels && (labels->mode == LabelMode::SequenceTags || labels->mode == LabelMode::CausalLM))
        return labels->ignore_index;
    return RunIgnoreIndex(config);
}

ResolvedLossConfiguration ResolveLossConfigurationImpl(
    const TrainingConfiguration& config, const LabelPolicy* labels = nullptr) {
    ResolvedLossConfiguration out;
    out.loss_type = config.loss_type;
    out.loss_name = config.GetLossName();
    out.reduction = ResolveLossReduction(config);

    switch (config.loss_type) {
        case gui::NodeType::CrossEntropyLoss:
            out.ignore_index_applicable = true;
            out.ignore_index = LossIgnoreIndex(config, labels);
            out.class_weights_applicable = true;
            out.class_weights = ResolveCrossEntropyClassWeights(config, labels);
            out.label_smoothing_applicable = true;
            out.label_smoothing = ResolveLabelSmoothing(config);
            break;
        case gui::NodeType::FocalLoss:
            out.alpha = ResolveLossFloatParam(
                config, "alpha", 0.25f, 0.0f, "FocalLoss alpha");
            out.gamma = ResolveLossFloatParam(
                config, "gamma", 2.0f, 0.0f, "FocalLoss gamma");
            break;
        case gui::NodeType::BCEWithLogits:
            out.pos_weight = ResolveBCEWithLogitsPosWeight(config);
            out.label_smoothing_applicable = true;
            out.label_smoothing = ResolveLabelSmoothing(config);
            break;
        case gui::NodeType::SmoothL1Loss:
            out.beta = ResolveLossFloatParam(config, "beta", 1.0f, 0.0f, "SmoothL1 beta");
            break;
        case gui::NodeType::HuberLoss:
            out.beta = ResolveLossFloatParam(config, "beta", 1.0f, 0.0f, "Huber beta");
            if (*out.beta == 0.0f) throw std::runtime_error("Huber beta must be positive");
            break;
        case gui::NodeType::NLLLoss:
            out.ignore_index_applicable = true;
            out.ignore_index = LossIgnoreIndex(config, labels);
            break;
        // One mean over the batch's events (Breslow ties): no reduction to choose.
        case gui::NodeType::CoxLoss:
        // The mean over the clips, each counting once.
        case gui::NodeType::SISDRLoss:
        case gui::NodeType::MultiResolutionStftLoss:
            out.reduction = Reduction::Mean;
            break;
        // One mean over the pairs; beta scales the margin inside the sigmoid.
        case gui::NodeType::PreferencePairLoss:
            out.reduction = Reduction::Mean;
            out.ignore_index_applicable = true;
            out.ignore_index = LossIgnoreIndex(config, labels);
            out.beta = ResolveLossFloatParam(
                config, "beta", 0.1f, 0.0f, "PreferencePairLoss beta");
            break;
        case gui::NodeType::SoftDiceLoss:
            out.smooth = ResolveLossFloatParam(
                config, "smooth", 1.0f, 0.0f, "SoftDice smooth");
            break;
        case gui::NodeType::TverskyLoss:
            out.alpha = ResolveLossFloatParam(
                config, "alpha", 0.5f, 0.0f, "Tversky alpha");
            out.beta = ResolveLossFloatParam(
                config, "beta", 0.5f, 0.0f, "Tversky beta");
            out.smooth = ResolveLossFloatParam(
                config, "smooth", 1.0f, 0.0f, "Tversky smooth");
            break;
        case gui::NodeType::JaccardLoss:
            out.smooth = ResolveLossFloatParam(
                config, "smooth", 1.0f, 0.0f, "Jaccard smooth");
            break;
        // The backend losses check the exact ranges (Triplet > 0, Cosine
        // Embedding <= 1) on construction.
        case gui::NodeType::TripletLoss:
            out.margin = ResolveLossFloatParam(
                config, "margin", 1.0f, 0.0f, "Triplet margin");
            break;
        case gui::NodeType::ContrastiveLoss:
            out.margin = ResolveLossFloatParam(
                config, "margin", 1.0f, 0.0f, "Contrastive margin");
            break;
        case gui::NodeType::CosineEmbeddingLoss:
            out.margin = ResolveLossFloatParam(
                config, "margin", 0.0f, -1.0f, "Cosine Embedding margin");
            break;
        // The scale is the Cosine Dense's, which the compiler wrote here.
        case gui::NodeType::AngularMarginLoss:
            out.reduction = Reduction::Mean;
            out.margin = ResolveAngularMargin(config.loss_params).margin;
            break;
        case gui::NodeType::MatchingPairsLoss:
            out.reduction = Reduction::Mean;
            break;
        default:
            break;
    }
    return out;
}

std::unique_ptr<Loss> BuildLossFromConfigImpl(const TrainingConfiguration& config, const LabelPolicy* labels) {
    const ResolvedLossConfiguration resolved =
        ResolveLossConfigurationImpl(config, labels);
    const Reduction reduction = resolved.reduction;
    switch (config.loss_type) {
        case gui::NodeType::CrossEntropyLoss: {
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using CrossEntropy loss "
                         "(reduction={}, ignore_index={}, class_weights={}, "
                         "label_smoothing={})",
                         ReductionName(reduction), resolved.ignore_index,
                         resolved.class_weights.size(),
                         resolved.label_smoothing);
            return std::make_unique<CrossEntropyLoss>(
                reduction, resolved.ignore_index, resolved.class_weights,
                resolved.label_smoothing);
        }
        case gui::NodeType::FocalLoss: {
            const float alpha = resolved.alpha.value();
            const float gamma = resolved.gamma.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Focal loss "
                         "(reduction={}, alpha={}, gamma={})",
                         ReductionName(reduction), alpha, gamma);
            return std::make_unique<FocalLoss>(
                alpha, gamma, reduction);
        }
        case gui::NodeType::MSELoss:
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using MSE loss (reduction={})",
                         ReductionName(reduction));
            return CreateLoss(LossType::MSE, reduction);
        case gui::NodeType::BCELoss:
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using BCE loss (reduction={})",
                         ReductionName(reduction));
            return CreateLoss(LossType::BinaryCrossEntropy, reduction);
        case gui::NodeType::BCEWithLogits: {
            const float pos_weight = resolved.pos_weight.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using BCEWithLogits loss "
                         "(reduction={}, pos_weight={}, label_smoothing={})",
                         ReductionName(reduction), pos_weight,
                         resolved.label_smoothing);
            return std::make_unique<BCEWithLogitsLoss>(
                reduction, pos_weight, resolved.label_smoothing);
        }
        case gui::NodeType::L1Loss:
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using L1 loss (reduction={})",
                         ReductionName(reduction));
            return CreateLoss(LossType::L1, reduction);
        case gui::NodeType::SmoothL1Loss: {
            const float beta = resolved.beta.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using SmoothL1 loss "
                         "(reduction={}, beta={})",
                         ReductionName(reduction), beta);
            return CreateLoss(LossType::SmoothL1, reduction, beta);
        }
        case gui::NodeType::HuberLoss: {
            const float delta = resolved.beta.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Huber loss "
                         "(reduction={}, delta={})",
                         ReductionName(reduction), delta);
            return CreateLoss(LossType::Huber, reduction, delta);
        }
        case gui::NodeType::NLLLoss: {
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using NLL loss "
                         "(reduction={}, ignore_index={})",
                         ReductionName(reduction), resolved.ignore_index);
            return std::make_unique<NLLLoss>(
                reduction, resolved.ignore_index);
        }
        case gui::NodeType::PreferencePairLoss: {
            // The preference step uses the token cross-entropy loss object for
            // its per-token terms and metrics; the executor tells the step
            // apart by config.loss_type.
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Preference (DPO) loss "
                         "(beta={}, ignore_index={}); per-token terms and metrics "
                         "from the token cross-entropy loss",
                         resolved.beta.value(), resolved.ignore_index);
            return std::make_unique<CrossEntropyLoss>(
                Reduction::Mean, resolved.ignore_index);
        }
        case gui::NodeType::SoftDiceLoss: {
            const float smooth = resolved.smooth.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using SoftDice loss "
                         "(reduction={}, smooth={})",
                         ReductionName(reduction), smooth);
            return std::make_unique<SoftDiceLoss>(reduction, smooth);
        }
        case gui::NodeType::TverskyLoss: {
            const float alpha = resolved.alpha.value();
            const float beta = resolved.beta.value();
            const float smooth = resolved.smooth.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Tversky loss "
                         "(reduction={}, alpha={}, beta={}, smooth={})",
                         ReductionName(reduction), alpha, beta, smooth);
            return std::make_unique<TverskyLoss>(
                reduction, alpha, beta, smooth);
        }
        case gui::NodeType::JaccardLoss: {
            const float smooth = resolved.smooth.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Jaccard loss "
                         "(reduction={}, smooth={})",
                         ReductionName(reduction), smooth);
            return std::make_unique<JaccardLoss>(reduction, smooth);
        }
        case gui::NodeType::TripletLoss: {
            // Over the Triplet Dataset Builder's stacked [anchors; positives;
            // negatives] embeddings; mean over triplets as torch.
            const float margin = resolved.margin.value();
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Triplet loss "
                         "(stacked batch, margin={})", margin);
            return std::make_unique<StackedTripletLoss>(margin, config.metric_mining);
        }
        case gui::NodeType::ContrastiveLoss:
        case gui::NodeType::CosineEmbeddingLoss: {
            // Over the Pair Dataset Builder's stacked [firsts; seconds]
            // embeddings; mean over pairs.
            const float margin = resolved.margin.value();
            const bool contrastive = config.loss_type == gui::NodeType::ContrastiveLoss;
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using {} loss (stacked pairs, margin={})",
                         contrastive ? "Contrastive" : "Cosine Embedding", margin);
            return std::make_unique<StackedPairLoss>(
                contrastive ? StackedPairLoss::Kind::Contrastive : StackedPairLoss::Kind::CosineEmbedding,
                margin, config.metric_mining);
        }
        case gui::NodeType::AngularMarginLoss: {
            const auto scale = config.loss_params.find(kMarginScaleParameter);
            if (scale == config.loss_params.end())
                throw std::runtime_error("Angular Margin Loss has no scale: it takes the scale of the Cosine Dense "
                                         "before it");
            const float value = std::stof(scale->second);
            // Built with the whole margin; a training run sets each epoch's
            // (AngularMarginInEpoch), and validation reads the whole one.
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Angular Margin loss (margin={}, scale={})",
                                resolved.margin.value(), value);
            return std::make_unique<AngularMarginLoss>(value, resolved.margin.value(), Reduction::Mean);
        }
        case gui::NodeType::MatchingPairsLoss: {
            // The form is the Paired Embeddings', which the compiler wrote here.
            if (config.loss_params.count(kPairFormParameter) == 0)
                throw std::runtime_error("Matching Pairs Loss has no form: it takes the form of the Paired Embeddings "
                                         "before it");
            PairedEmbeddingsSettings pairs;
            if (const std::string error = ReadPairedEmbeddings(config.loss_params, pairs); !error.empty())
                throw std::invalid_argument("Matching Pairs Loss: " + error);
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Matching Pairs loss ({}, mean over the rows)",
                                kPairFormWords[static_cast<size_t>(pairs.form)]);
            return std::make_unique<MatchingPairsLoss>(pairs.form, reduction);
        }
        case gui::NodeType::CoxLoss:
            // Breslow's partial likelihood over the batch, mean over its
            // events, on the device (time + event targets, [B, 2]).
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using Cox loss (Breslow ties, mean over the batch's events)");
            return std::make_unique<CoxLoss>();
        case gui::NodeType::SISDRLoss: {
            bool zero_mean = false;
            if (const std::string error = ReadSiSdrLoss(config.loss_params, zero_mean); !error.empty())
                throw std::invalid_argument("SI-SDR Loss: " + error);
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using SI-SDR loss (each clip's mean {}, mean over the clips)",
                                zero_mean ? "removed first" : "kept");
            return std::make_unique<SISDRLoss>(zero_mean);
        }
        case gui::NodeType::MultiResolutionStftLoss: {
            StftLossSettings settings;
            const int sample_rate = config.audio_preprocessing.spec.sample_rate;
            std::string error = ReadStftLoss(config.loss_params, settings);
            if (error.empty()) error = StftLossRefusal(settings, sample_rate);
            if (!error.empty()) throw std::invalid_argument("Multi-Resolution STFT Loss: " + error);
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using multi-resolution STFT loss (weights {} and {}). {}",
                                settings.options.convergence_weight, settings.options.magnitude_weight,
                                StftLossRateNote(settings, sample_rate));
            return std::make_unique<MultiResolutionStftLoss>(StftLossResolutions(settings, sample_rate), settings.options);
        }
        case gui::NodeType::PluginCustom: {
            // An extension loss (TOFIX125 P7): its factory builds the loss,
            // guarded so its result is checked and errors name the node.
            auto& registry = ExtensionNodeRegistry::Instance();
            const auto factory = registry.LossFactory(config.loss_extension_type_id);
            const std::string label = "extension loss '" + config.loss_extension_name + "' (" +
                                      config.loss_extension_type_id + ")";
            if (!factory) {
                throw std::runtime_error(label + " is not installed");
            }
            std::string error;
            std::unique_ptr<Loss> loss;
            try {
                loss = factory->CreateLoss(config.loss_params, error);
            } catch (const std::exception& e) {
                error = e.what();
            }
            if (!loss) {
                throw std::runtime_error(label + " could not create its loss" +
                                         (error.empty() ? std::string() : ": " + error));
            }
            CYXWIZ_BUILDER_INFO("TrainingExecutor: Using extension loss {}", config.loss_extension_type_id);
            return std::make_unique<GuardedExtensionLoss>(
                std::move(loss), config.loss_extension_name,
                config.loss_extension_type_id, registry.ProviderLease(config.loss_extension_type_id));
        }
        default:
            // Training another objective than the graph's would be silent
            // and wrong; the compiler should have refused this node.
            throw std::runtime_error(
                "ModelBuilder has no loss implementation for node type " +
                std::to_string(static_cast<int>(config.loss_type)));
    }
}

std::string ParseStringParam(const CompiledLayer& layer,
                             const std::string& key,
                             const std::string& fallback) {
    auto it = layer.parameters.find(key);
    if (it == layer.parameters.end()) {
        return fallback;
    }
    return it->second;
}

// An Embedding weights file: a matrix of numbers (spaces or commas) with one
// row per token id, or word vectors as text, a word and its values per line
// in file order (word2vec / fastText .vec after its "count dim" header, GloVe
// .txt). With `values` null only the shape is counted.
bool ReadEmbeddingWeightsText(const std::string& path, size_t& rows, size_t& cols,
                              std::vector<float>* values, std::string& error) {
    rows = 0;
    cols = 0;
    std::ifstream in(path);
    if (!in.is_open()) {
        error = "could not open embedding weights file: " + path;
        return false;
    }
    // Fields split by white space; a matrix may also use commas. A word file's
    // word is its line's first field as written ("," and "#" are words too).
    const auto split = [](std::string line, bool commas) {
        if (commas) std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream iss(line);
        std::vector<std::string> tokens;
        std::string token;
        while (iss >> token) tokens.push_back(token);
        return tokens;
    };
    const auto number = [](const std::string& token, float& out) {
        char* end = nullptr;
        out = std::strtof(token.c_str(), &end);
        return end != token.c_str() && *end == '\0';
    };
    const auto integer = [](const std::string& token) {
        return !token.empty() && std::all_of(token.begin(), token.end(),
                                             [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    bool words = false;  // each line starts with its word
    const auto add_row = [&](const std::vector<std::string>& tokens) {
        const size_t first = words ? 1 : 0;
        const size_t width = tokens.size() > first ? tokens.size() - first : 0;
        if (cols == 0) {
            cols = width;
        } else if (width != cols) {
            error = "embedding weights file has inconsistent row widths (row " + std::to_string(rows + 1) + ")";
            return false;
        }
        if (values) {
            for (size_t i = first; i < tokens.size(); ++i) {
                float value = 0.0f;
                if (!number(tokens[i], value)) {
                    error = "embedding weights file has a value that is not a number in row " +
                            std::to_string(rows + 1) + ": '" + tokens[i] + "'";
                    return false;
                }
                values->push_back(value);
            }
        }
        ++rows;
        return true;
    };
    // The format is known from the first line, or from the second when the
    // first holds two whole numbers (a "count dim" header, or a matrix row).
    bool decided = false;
    std::vector<std::string> two_numbers;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        // "#" starts a comment in a matrix (the starter builder's header line).
        if (line.empty() || (!words && line[0] == '#')) continue;
        if (!decided) {
            const auto fields = split(line, false);
            if (fields.empty()) continue;
            float value = 0.0f;
            const bool rest_numbers = std::all_of(fields.begin() + 1, fields.end(),
                                                  [&](const std::string& f) { return number(f, value); });
            if (two_numbers.empty() && fields.size() == 2 && integer(fields[0]) && integer(fields[1])) {
                two_numbers = fields;
                continue;
            }
            if (!two_numbers.empty()) {
                const bool header = !number(fields[0], value) && rest_numbers &&
                                    fields.size() == std::stoull(two_numbers[1]) + 1;
                if (header) {
                    words = true;
                } else if (!add_row(two_numbers)) {
                    return false;
                }
            } else {
                words = !number(fields[0], value) && fields.size() > 1 && rest_numbers;
            }
            decided = true;
        }
        const auto tokens = split(line, !words);
        if (tokens.empty()) continue;
        if (!add_row(tokens)) return false;
    }
    if (!decided && !two_numbers.empty() && !add_row(two_numbers)) return false;
    if (rows == 0 || cols == 0) {
        error = "no embedding rows found in " + path;
        return false;
    }
    return true;
}

Tensor LoadEmbeddingWeightsTextFile(const std::string& path,
                                    size_t expected_rows,
                                    size_t expected_cols) {
    std::vector<float> values;
    size_t rows = 0;
    size_t cols = 0;
    std::string error;
    if (!ReadEmbeddingWeightsText(path, rows, cols, &values, error)) {
        throw std::runtime_error(error);
    }

    if (rows != expected_rows || cols != expected_cols) {
        std::ostringstream msg;
        msg << "embedding weights shape mismatch: expected "
            << expected_rows << " x " << expected_cols
            << ", got " << rows << " x " << cols;
        throw std::runtime_error(msg.str());
    }

    return Tensor({rows, cols}, values.data(), DataType::Float32);
}

} // namespace

int RunIgnoreIndex(const TrainingConfiguration& config) {
    auto it = config.loss_params.find("ignore_index");
    if (it != config.loss_params.end() && !it->second.empty()) {
        return ParseLossIgnoreIndex(it->second);
    }
    if (config.sequence_batch.enabled &&
        config.sequence_batch.create_causal_lm_targets) {
        return config.sequence_batch.target_ignore_index;
    }
    if (config.sequence_batch.enabled) {
        return config.sequence_batch.ignore_index;
    }
    return -100;
}

bool InspectEmbeddingWeightsFile(const std::string& path, size_t& rows, size_t& cols, std::string& error) {
    return ReadEmbeddingWeightsText(path, rows, cols, nullptr, error);
}

std::unique_ptr<Loss> BuildLossFromConfig(
    const TrainingConfiguration& config, const LabelPolicy* labels) {
    return BuildLossFromConfigImpl(config, labels);
}

ResolvedLossConfiguration ResolveLossConfiguration(
    const TrainingConfiguration& config, const LabelPolicy* labels) {
    return ResolveLossConfigurationImpl(config, labels);
}

std::unique_ptr<Optimizer> BuildOptimizerFromConfig(
    const TrainingConfiguration& config) {
    return BuildOptimizerFromConfigImpl(config);
}

ResolvedOptimizerConfiguration ResolveOptimizerConfiguration(
    const TrainingConfiguration& config) {
    return ResolveOptimizerConfigurationImpl(config);
}

std::map<size_t, size_t> CompiledLayerOfModule(const std::vector<BuiltModuleProvenance>& provenance) {
    std::map<size_t, size_t> layer_of_module;
    for (const auto& entry : provenance)
        if (entry.module_index) layer_of_module[*entry.module_index] = entry.compiled_layer_index;
    return layer_of_module;
}

BuiltModel BuildSequentialFromConfig(const TrainingConfiguration& config, const LabelPolicy* labels) {
    BuiltModel out;

    try {
        out.model = std::make_unique<SequentialModel>();
        if (!BuildSequential(*out.model, config, &out.module_provenance)) {
            out.error_message = errors::FormatError(
                errors::Compiler::UnsupportedTrainingNode,
                "ModelBuilder could not add any supported trainable layers");
            out.model.reset();
            return out;
        }

        out.loss = BuildLossFromConfig(config, labels);
        out.optimizer = BuildOptimizerFromConfig(config);
        if (!out.loss) {
            out.error_message = errors::FormatError(
                errors::Training::LossSetupFailed,
                "ModelBuilder failed to create loss");
            out.model.reset();
            return out;
        }
        if (!out.optimizer) {
            out.error_message = errors::FormatError(
                errors::Training::OptimizerSetupFailed,
                "ModelBuilder failed to create optimizer");
            out.model.reset();
            out.loss.reset();
            return out;
        }

        CYXWIZ_BUILDER_INFO("TrainingExecutor: Using {} optimizer with lr={}",
                     config.GetOptimizerName(), config.learning_rate);
    } catch (const std::exception& e) {
        out.error_message = errors::FormatError(
            errors::Training::ModelBuildFailed,
            "ModelBuilder failed to build model/loss/optimizer",
            e.what());
        out.model.reset();
        out.loss.reset();
        out.optimizer.reset();
    }

    return out;
}

bool VisitModelLayers(const TrainingConfiguration& config, const std::vector<bool>& describe,
                      const BuiltLayerVisitor& visit, std::string& error) {
    try {
        SequentialModel layer;
        std::vector<BuiltModuleProvenance> provenance;
        const LayerWalk walk{describe, visit};
        return BuildSequential(layer, config, &provenance, &walk);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

QuietModelBuildScope::QuietModelBuildScope() : previous_(g_quiet_build_log) {
    g_quiet_build_log = true;
}

QuietModelBuildScope::~QuietModelBuildScope() {
    g_quiet_build_log = previous_;
}

namespace {

// Where each node's modules end; a node without one (a Dropout of 0) ends
// where the layer before it did.
std::map<int, size_t> NodeEnds(const std::vector<BuiltModuleProvenance>& provenance) {
    std::map<int, size_t> ends;
    size_t modules = 0;
    for (const auto& entry : provenance) {
        if (entry.module_index) modules = *entry.module_index + 1;
        ends[entry.node_id] = modules;
    }
    return ends;
}

// The same, of the layer stack `config` builds; empty when it cannot be built.
std::map<int, size_t> NodeEndsOf(const TrainingConfiguration& config) {
    const QuietModelBuildScope quiet;
    std::vector<BuiltModuleProvenance> provenance;
    std::string error;
    const bool built = VisitModelLayers(
        config, std::vector<bool>(config.layers.size(), false),
        [&provenance](const SequentialModel&, const std::vector<BuiltModuleProvenance>& layer) {
            provenance.insert(provenance.end(), layer.begin(), layer.end());
        },
        error);
    if (!built) {
        spdlog::error("ModelBuilder: the layers of the model could not be counted: {}", error);
        return {};
    }
    return NodeEnds(provenance);
}

}  // namespace

void GiveNodeEnds(IExecutableModel& model, const TrainingConfiguration& config) {
    auto* chain = dynamic_cast<SequentialExecutableModel*>(&model);
    if (!chain || chain->HasNodeEnds() || config.embedding_node_id < 0) return;
    chain->SetNodeEnds(NodeEndsOf(config));  // empty: the forward that stops after a layer refuses
}

std::optional<size_t> ModulesUpToEmbedding(const TrainingConfiguration& config) {
    if (config.embedding_node_id < 0 || config.RunsOnGraphRuntime()) return std::nullopt;
    const auto ends = NodeEndsOf(config);
    const auto end = ends.find(config.embedding_node_id);
    return end == ends.end() || end->second == 0 ? std::nullopt : std::optional(end->second);
}

BuiltExecutableModel BuildExecutableFromConfig(const TrainingConfiguration& config, const LabelPolicy* labels) {
    if (config.RunsOnGraphRuntime()) {
        return BuildGraphExecutableFromConfig(config, labels);
    }

    BuiltExecutableModel out;
    BuiltModel sequential = BuildSequentialFromConfig(config, labels);
    if (!sequential.ok()) {
        out.error_message = sequential.error_message;
        out.module_provenance = std::move(sequential.module_provenance);
        return out;
    }

    auto model = std::make_unique<SequentialExecutableModel>(std::move(sequential.model));
    model->SetNodeEnds(NodeEnds(sequential.module_provenance));
    out.model = std::move(model);
    RouteSequenceLengths(*out.model, config);
    out.loss = std::move(sequential.loss);
    out.optimizer = std::move(sequential.optimizer);
    out.module_provenance = std::move(sequential.module_provenance);
    return out;
}

BuiltExecutableModel BuildNetworkFromLayers(const std::vector<CompiledLayer>& layers, size_t input_size) {
    BuiltExecutableModel out;
    TrainingConfiguration config;
    config.layers = layers;
    config.input_size = input_size;
    try {
        auto model = std::make_unique<SequentialModel>();
        if (!BuildSequential(*model, config, nullptr)) {
            out.error_message = "The network has no layers the model builder can build";
            return out;
        }
        out.model = std::make_unique<SequentialExecutableModel>(std::move(model));
    } catch (const std::exception& e) {
        out.error_message = e.what();
    }
    return out;
}

BuiltExecutableModel BuildGraphExecutableFromConfig(const TrainingConfiguration& config, const LabelPolicy* labels) {
    BuiltExecutableModel out;

    std::vector<int> layer_node_ids;
    layer_node_ids.reserve(config.layers.size());
    for (const auto& layer : config.layers) {
        layer_node_ids.push_back(layer.node_id);
    }

    const bool has_graph_ops = !config.graph_op_node_ids.empty();

    // Multi-input layers (Cross Attention), a source with named parts and
    // several losses run in the graph runtime even when the graph has no
    // merge / split ops.
    if (!has_graph_ops && config.multi_input_layer_node_ids.empty() && !config.HasFields() &&
        config.losses.size() <= 1) {
        std::string reason;
        if (!GraphExecutableModel::CanRunLinearPlan(config.graph_plan,
                                                   layer_node_ids,
                                                   &reason)) {
            out.error_message = errors::FormatError(
                errors::Training::ModelBuildFailed,
                "GraphExecutableModel cannot build graph executable",
                reason);
            spdlog::warn("{}", out.error_message);
            return out;
        }
    }

    BuiltModel sequential;
    if (!config.layers.empty()) {
        sequential = BuildSequentialFromConfig(config, labels);
        if (!sequential.ok()) {
            out.error_message = sequential.error_message;
            out.module_provenance = std::move(sequential.module_provenance);
            return out;
        }
    } else {
        try {
            sequential.model = std::make_unique<SequentialModel>();
            sequential.loss = BuildLossFromConfig(config, labels);
            sequential.optimizer = BuildOptimizerFromConfig(config);
        } catch (const std::exception& e) {
            out.error_message = errors::FormatError(
                errors::Training::ModelBuildFailed,
                "GraphExecutableModel failed to build loss/optimizer",
                e.what());
            return out;
        }
        if (!sequential.loss || !sequential.optimizer) {
            out.error_message = errors::FormatError(
                errors::Training::ModelBuildFailed,
                "GraphExecutableModel failed to create loss or optimizer");
            return out;
        }
        CYXWIZ_BUILDER_INFO("TrainingExecutor: Using {} optimizer with lr={}",
                     config.GetOptimizerName(), config.learning_rate);
    }

    out.model = std::make_unique<GraphExecutableModel>(
        std::move(sequential.model),
        config.graph_plan,
        std::move(layer_node_ids),
        config.graph_op_node_ids);
    // A graph with branches reads padded rows' lengths too (the walk follows
    // its edges, sequence_length_readers.h).
    try {
        RouteSequenceLengths(*out.model, config);
    } catch (const std::invalid_argument& error) {
        out.model.reset();
        out.error_message = errors::FormatError(errors::Training::ModelBuildFailed, "Invalid sequence length routes",
                                               error.what());
        return out;
    }
    out.loss = std::move(sequential.loss);
    out.optimizer = std::move(sequential.optimizer);
    out.module_provenance = std::move(sequential.module_provenance);
    return out;
}

} // namespace cyxwiz
