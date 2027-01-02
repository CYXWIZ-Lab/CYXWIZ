#include "model_cut_contract.h"

#include "frozen_layers.h"
#include "graph_compiler.h"
#include "loss_node_types.h"
#include "noise_removal.h"
#include "normalization_regularization_configuration_policy.h"
#include "recurrent_configuration_policy.h"
#include "sequence_conv_section.h"
#include "sequence_length_readers.h"
#include "sequence_pool_layers.h"
#include "sha256_digest.h"
#include "spatial_layer_shapes.h"
#include "speaker_layers.h"
#include "spatial_sequential_head.h"
#include "training_parameter_contract.h"
#include "transformer_configuration_policy.h"

#include <cyxwiz/cyxwiz.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cyxwiz {

namespace {

using Json = nlohmann::json;
using T = gui::NodeType;
using Width = std::optional<size_t>;
using Dims = std::optional<std::vector<size_t>>;

constexpr const char* kInputPart = "input";
constexpr const char* kLabelsPart = "labels";

// ---------------------------------------------------------------- settings

std::string Text(const CompiledLayer& layer, const char* key, const char* fallback) {
    const auto it = layer.parameters.find(key);
    return it == layer.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
}

bool Flag(const CompiledLayer& layer, const char* key, bool fallback = false) {
    const std::string value = Text(layer, key, fallback ? "true" : "false");
    return value == "true" || value == "1";
}

// As the builder reads a number: the fallback for one it cannot read.
size_t Size(const CompiledLayer& layer, const char* key, size_t fallback, size_t least = 0) {
    size_t value = fallback;
    try {
        value = static_cast<size_t>(std::stoul(Text(layer, key, "")));
    } catch (const std::exception&) {
    }
    return (std::max)(value, least);
}

float Number(const CompiledLayer& layer, const char* key) {
    try {
        return std::stof(Text(layer, key, "0"));
    } catch (const std::exception&) {
        return 0.0f;
    }
}

Width Known(size_t width) { return width > 0 ? Width(width) : std::nullopt; }

Width Times(Width a, Width b) { return a && b ? Width(*a * *b) : std::nullopt; }

Dims Shape(std::initializer_list<Width> sizes) {
    std::vector<size_t> shape;
    for (const Width& size : sizes) {
        if (!size) return std::nullopt;
        shape.push_back(*size);
    }
    return shape;
}

Dims KnownShape(const std::vector<size_t>& shape) {
    const bool known = !shape.empty() && std::find(shape.begin(), shape.end(), size_t{0}) == shape.end();
    return known ? Dims(shape) : std::nullopt;
}

NormalizationRegularizationConfiguration NormalizationOf(const CompiledLayer& layer) {
    NormalizationRegularizationConfiguration configuration;
    if (const auto reason =
            ResolveNormalizationRegularizationConfiguration(layer.type, layer.parameters, configuration))
        throw std::invalid_argument("'" + layer.name + "': " + *reason);
    return configuration;
}

TransformerConfiguration TransformerOf(const CompiledLayer& layer) {
    TransformerConfiguration configuration;
    if (const auto reason = ResolveTransformerConfiguration(layer.type, layer.parameters, configuration))
        throw std::invalid_argument("'" + layer.name + "': " + *reason);
    return configuration;
}

bool TiesEmbeddingTable(const CompiledLayer& layer) {
    return layer.type == T::TimeDistributed && (Flag(layer, "tie_embedding") || Text(layer, "tie_embedding", "") == "True");
}

bool IsFrozen(const CompiledLayer& layer) {
    if (Flag(layer, frozen::kFrozen)) return true;
    // A table loaded from a file has a setting of its own.
    return layer.type == T::Embedding && Flag(layer, "freeze") &&
           (!Text(layer, "weights_file", "").empty() || !Text(layer, "embedding_weights_file", "").empty());
}

// ------------------------------------------------- each layer's own tensors

// The parameters of the module the builder makes for a layer, by the module's
// names and in GetState's order. The backend modules own these shapes and give
// them only once built; test_model_cut_contract.cpp holds this to them.
struct LayerState {
    std::map<std::string, Dims> tensors;
    bool known = true;
};

void AddNorm(LayerState& state, const std::string& prefix, Width features, bool beta = true) {
    state.tensors[prefix + "gamma"] = Shape({features});
    if (beta) state.tensors[prefix + "beta"] = Shape({features});
}

void AddAttention(LayerState& state, const std::string& prefix, Width width, size_t heads, size_t kv_heads, bool bias,
                  bool qk_norm) {
    const Width head = width && heads > 0 ? Width(*width / heads) : std::nullopt;
    const Width kv = Times(head, Width(kv_heads > 0 ? kv_heads : heads));
    state.tensors[prefix + "W_q"] = state.tensors[prefix + "W_o"] = Shape({width, width});
    state.tensors[prefix + "W_k"] = state.tensors[prefix + "W_v"] = Shape({kv, width});
    if (bias) {
        state.tensors[prefix + "b_q"] = state.tensors[prefix + "b_o"] = Shape({width});
        state.tensors[prefix + "b_k"] = state.tensors[prefix + "b_v"] = Shape({kv});
    }
    if (qk_norm) state.tensors[prefix + "q_norm_gamma"] = state.tensors[prefix + "k_norm_gamma"] = Shape({head});
}

void AddDense(LayerState& state, const std::string& prefix, Width in, Width out, bool bias) {
    state.tensors[prefix + "weights"] = Shape({out, in});
    if (bias) state.tensors[prefix + "bias"] = Shape({out});
}

void AddRecurrent(LayerState& state, const CompiledLayer& layer, Width input) {
    const size_t hidden = Size(layer, "hidden_size", 128, 1);
    const size_t gates = (layer.type == T::LSTM ? 4 : layer.type == T::GRU ? 3 : 1) * hidden;
    const bool both_ways = Flag(layer, "bidirectional");
    const std::vector<std::string> ways =
        both_ways ? std::vector<std::string>{".forward.", ".reverse."} : std::vector<std::string>{"_"};
    const size_t levels = Size(layer, "num_layers", 1, 1);
    for (size_t level = 0; level < levels; ++level) {
        const Width in = level == 0 ? input : Width(hidden * ways.size());
        for (const std::string& way : ways) {
            const std::string prefix = "layer" + std::to_string(level) + way;
            state.tensors[prefix + "W_ih"] = Shape({gates, in});
            state.tensors[prefix + "W_hh"] = Shape({gates, hidden});
            state.tensors[prefix + "b_ih"] = state.tensors[prefix + "b_hh"] = Shape({gates});
        }
    }
}

void AddTransformer(LayerState& state, const CompiledLayer& layer) {
    const TransformerConfiguration c = TransformerOf(layer);
    const Width d = Known(c.model_width), ff = Known(c.feedforward_width);
    if (layer.type == T::TransformerEncoder) {
        AddAttention(state, "self_attn.", d, c.num_heads, 0, true, false);
        AddNorm(state, "norm1.", d);
        AddNorm(state, "norm2.", d);
        AddDense(state, "linear1.", d, ff, true);
        AddDense(state, "linear2.", ff, d, true);
        return;
    }
    const bool beta = c.norm_type != "rms_norm";
    AddAttention(state, "self_attn.", d, c.num_heads, c.num_kv_heads, c.attention_bias, c.qk_norm);
    AddNorm(state, "norm1.", d, beta);
    if (c.block_layout != "parallel") AddNorm(state, "norm2.", d, beta);
    AddDense(state, "linear1.", d, ff, c.ffn_bias);
    AddDense(state, "linear2.", ff, d, c.ffn_bias);
    if (c.ffn_type == "gated") AddDense(state, "ffn_gate.", d, ff, c.ffn_bias);
    if (c.sandwich_norm) {
        AddNorm(state, "post_attn_norm.", d, beta);
        AddNorm(state, "post_ffn_norm.", d, beta);
    }
    if (c.repeat > 1 && c.step_signal == "step_embedding") state.tensors["step_embedding"] = Shape({c.repeat, d});
}

// `width`: the features a row or a step brings; `channels`: an image's or a
// Conv1D section's.
LayerState StateOf(const TrainingConfiguration& config, const CompiledLayer& layer, Width width, Width channels) {
    LayerState state;
    const auto weight = [&state](const char* name, Dims shape) { state.tensors[name] = std::move(shape); };
    const auto geometry = [&layer](Width in) {
        return spatial::ResolveGeometry(layer.type, layer.parameters, in.value_or(0));
    };
    switch (layer.type) {
        case T::Dense: {
            const Width units = Known(layer.units > 0 ? static_cast<size_t>(layer.units) : Size(layer, "units", 0));
            weight("weight", Shape({units, width}));
            weight("bias", Shape({units}));
            break;
        }
        case T::TimeDistributed: {
            if (TiesEmbeddingTable(layer)) break;
            const size_t fallback = Size(layer, "out_features", config.output_size > 0 ? config.output_size : 64);
            const size_t units = layer.units > 0 ? static_cast<size_t>(layer.units) : Size(layer, "units", fallback, 1);
            weight("weight", Shape({units, width}));
            weight("bias", Shape({units}));
            break;
        }
        case T::Concatenate:  // the word and part-of-speech tables fused in one layer
            weight("word.weight", Shape({Size(layer, "word_num_embeddings", Size(layer, "num_embeddings", 10000), 2),
                                         Size(layer, "word_embedding_dim", Size(layer, "embedding_dim", 256), 1)}));
            weight("pos.weight",
                   Shape({Size(layer, "pos_num_embeddings", 128, 2), Size(layer, "pos_embedding_dim", 32, 1)}));
            break;
        case T::Embedding:
            weight("weight", Shape({Size(layer, "num_embeddings", 10000, 2), Size(layer, "embedding_dim", 256, 1)}));
            break;
        case T::PReLU:
            weight("alpha", Shape({Size(layer, "num_parameters", 1)}));
            break;
        case T::LSTM:
        case T::GRU:
        case T::RNN:
            AddRecurrent(state, layer, width);
            break;
        case T::TransformerEncoder:
        case T::TransformerDecoder:
        case T::CyxTransformerDecoder:
            AddTransformer(state, layer);
            break;
        case T::MultiHeadAttention: {
            const TransformerConfiguration c = TransformerOf(layer);
            AddAttention(state, "", Known(c.model_width), c.num_heads, c.num_kv_heads, c.use_bias, c.qk_norm);
            break;
        }
        case T::CrossAttention:
        case T::LinearAttention: {
            const std::string bias = Text(layer, "use_bias", "true");
            AddAttention(state, "", Size(layer, "embed_dim", 512), Size(layer, "num_heads", 8, 1), 0,
                         bias != "false" && bias != "0", false);
            break;
        }
        case T::PositionalEncoding: {
            const TransformerConfiguration c = TransformerOf(layer);
            if (c.encoding_type == "learned") weight("weight", Shape({c.max_sequence_length, Known(c.model_width)}));
            break;
        }
        case T::BatchNorm:
            for (const char* name : {"beta", "gamma", "running_mean", "running_var"})
                weight(name, Shape({channels ? channels : width}));
            break;
        case T::LayerNorm: {
            const NormalizationRegularizationConfiguration c = NormalizationOf(layer);
            if (!c.elementwise_affine) break;
            Width features = c.automatic_normalized_shape ? width : Width(1);
            for (const int size : c.normalized_shape) features = Times(features, static_cast<size_t>(size));
            AddNorm(state, "", features, !c.rms_norm);
            break;
        }
        case T::GroupNorm:
        case T::InstanceNorm:
            if (Flag(layer, "affine", layer.type == T::GroupNorm)) AddNorm(state, "", channels);
            break;
        case T::Conv1D:
        case T::Conv2D:
        case T::Conv3D:
        case T::DepthwiseConv2D:
        case T::ConvTranspose2D: {
            const auto g = geometry(layer.type == T::Conv3D ? width : channels);
            const size_t k = static_cast<size_t>(g.kernel);
            Width out = static_cast<size_t>(g.channels_out);
            if (layer.type == T::Conv1D) {
                const Width per_group = channels ? Width(*channels / static_cast<size_t>(g.groups)) : std::nullopt;
                weight("weights", Shape({out, per_group, k}));
            } else if (layer.type == T::Conv2D) {
                weight("weights", Shape({k, k, channels, out}));
            } else if (layer.type == T::Conv3D) {
                weight("weight", Shape({out, Times(width, k * k * k)}));
            } else if (layer.type == T::DepthwiseConv2D) {
                out = Times(channels, static_cast<size_t>(g.depth_multiplier));
                weight("weights", Shape({k, k, size_t{1}, out}));
            } else {
                weight("weights", Shape({k, k, out, channels}));
            }
            if (g.use_bias) weight("bias", Shape({out}));
            break;
        }
        case T::SqueezeExcitation: {
            const auto settings = spatial::ResolveSqueezeExcitation(channels.value_or(1), layer.parameters);
            const Width squeeze = channels ? Width(settings.squeeze) : std::nullopt;
            weight("reduce_weight", Shape({squeeze, channels}));
            weight("expand_weight", Shape({channels, squeeze}));
            if (settings.use_bias) {
                weight("reduce_bias", Shape({squeeze}));
                weight("expand_bias", Shape({channels}));
            }
            break;
        }
        case T::AttentivePool: {
            const AttentivePoolSettings settings = ResolveAttentivePool(layer.parameters);
            weight("attention_weight", Shape({settings.attention_size, Times(width, size_t{settings.context ? 3u : 1u})}));
            weight("attention_bias", Shape({settings.attention_size}));
            weight("score_weight", Shape({width, settings.attention_size}));
            weight("score_bias", Shape({width}));
            break;
        }
        case T::CosineDense:
            weight("weight", Shape({Known(layer.units > 0 ? static_cast<size_t>(layer.units) : 0), width}));
            break;
        default:
            state.known = layer.type != T::PluginCustom && !frozen::LayerNodeHoldsWeights(layer.type);
            break;
    }
    return state;
}

// In a training forward pass; empty for an extension, whose code decides.
std::optional<bool> DrawsRandom(const CompiledLayer& layer) {
    switch (layer.type) {
        case T::PluginCustom: return std::nullopt;
        case T::Dropout: return NormalizationOf(layer).dropout_rate > 0.0f;
        case T::LSTM:
        case T::GRU:
        case T::RNN: return Size(layer, "num_layers", 1) > 1 && RecurrentDropout(layer.parameters) > 0.0f;
        case T::CrossAttention: return Number(layer, "dropout") > 0.0f;
        case T::MultiHeadAttention: return TransformerOf(layer).dropout > 0.0f;
        case T::TransformerEncoder:
        case T::TransformerDecoder:
        case T::CyxTransformerDecoder: {
            const TransformerConfiguration c = TransformerOf(layer);
            return c.dropout > 0.0f || c.ffn_dropout > 0.0f;
        }
        default: return false;
    }
}

std::optional<bool> UpdatesStatistics(const CompiledLayer& layer) {
    if (layer.type == T::PluginCustom) return std::nullopt;
    return layer.type == T::BatchNorm &&
           (!IsFrozen(layer) || Text(layer, frozen::kStatistics, frozen::kStatisticsKeep) == frozen::kStatisticsUpdate);
}

// Compiled layers the builder makes no module for.
bool IsMarker(const CompiledLayer& layer) { return layer.type == T::Output || layer.type == T::SequenceTagOutput; }

// ------------------------------------------------------------- the contract

struct Reader {
    size_t unit = 0;
    size_t slot = 0;  // the reading unit's input or loss, by position
    bool gives_gradient = false;
    bool loss = false;  // a loss in that unit's place, not the unit itself
};

struct Flow {
    CutValue value;
    std::vector<Reader> readers;
};

class Description {
public:
    explicit Description(const TrainingConfiguration& config)
        : config_(config), on_paths_(RunsOnSequencePaths(config)) {}

    ModelCutContract Describe() {
        contract_.engine_version = GetVersionString();
        contract_.graph_fingerprint = config_.graph_fingerprint;
        AddUnits();
        AddState();
        if (config_.RunsOnGraphRuntime()) {
            AddGraphFlows();
        } else {
            AddStackFlows();
        }
        AddLengths();
        AddLosses();
        AddCuts();
        AddStep();
        AddFingerprint();
        AddUnknown();
        return std::move(contract_);
    }

private:
    struct Source {
        const CompiledLayer* layer = nullptr;     // null: a graph operation
        size_t layer_index = 0;
        const CompiledGraphNode* node = nullptr;  // null: a layer of a configuration without a plan
    };

    const CompiledGraphNode* PlanNode(int node_id) const {
        for (const auto& node : config_.graph_plan.nodes)
            if (node.node_id == node_id) return &node;
        return nullptr;
    }

    void AddUnits() {
        std::map<int, size_t> layer_of_node;
        for (size_t i = 0; i < config_.layers.size(); ++i) {
            const int id = config_.layers[i].node_id;
            if (id >= 0 && !layer_of_node.emplace(id, i).second)
                throw std::invalid_argument("two layers come from graph node " + std::to_string(id) +
                                            ": they cannot be told apart");
        }
        const auto add_layer = [this](size_t i) {
            if (IsMarker(config_.layers[i])) return;
            unit_of_layer_[i] = sources_.size();
            sources_.push_back({&config_.layers[i], i, PlanNode(config_.layers[i].node_id)});
        };
        if (!config_.RunsOnGraphRuntime()) {
            for (size_t i = 0; i < config_.layers.size(); ++i) add_layer(i);
        } else {
            if (!config_.graph_plan.available)
                throw std::invalid_argument("the graph's compiled plan is missing, so its links are not known");
            const auto& operations = config_.graph_op_node_ids;
            for (const auto& node : config_.graph_plan.nodes) {
                if (const auto layer = layer_of_node.find(node.node_id); layer != layer_of_node.end()) {
                    add_layer(layer->second);
                } else if (std::find(operations.begin(), operations.end(), node.node_id) != operations.end()) {
                    sources_.push_back({nullptr, 0, &node});
                }
            }
        }
        if (sources_.empty()) throw std::invalid_argument("the model has no layers");

        for (size_t u = 0; u < sources_.size(); ++u) {
            const Source& source = sources_[u];
            CutUnit unit;
            const int id = source.layer ? source.layer->node_id : source.node->node_id;
            unit.stable_id = id >= 0;
            unit.id = unit.stable_id ? "node" + std::to_string(id) : "position" + std::to_string(u);
            unit.name = source.layer ? source.layer->name : source.node->name;
            unit.type = source.layer ? source.layer->type : source.node->type;
            unit.draws_random = false;
            unit.updates_statistics = false;
            if (source.layer) {
                unit.extension_type_id = source.layer->extension_type_id;
                unit.extension_version = source.layer->extension_version;
                unit.draws_random = DrawsRandom(*source.layer);
                unit.updates_statistics = UpdatesStatistics(*source.layer);
                unit.makes_lengths = MakesSequenceLengths(config_, source.layer_index);
                unit.rescales_weights =
                    source.layer->type == T::Embedding && Number(*source.layer, "max_norm") > 0.0f;
            }
            if (unit.stable_id) unit_of_node_[id] = u;
            contract_.units.push_back(std::move(unit));
        }
    }

    // Names carry the module's position, and the builder puts reshaping
    // modules before some opening layers.
    void AddState() {
        const auto spatial_head = ResolveSpatialSequentialHead(config_);
        const auto section = ResolveSequenceConvSection(config_);
        size_t module = 0;
        std::optional<size_t> embedding;
        for (const auto& [i, u] : unit_of_layer_) {
            const CompiledLayer& layer = config_.layers[i];
            Width channels;
            if (spatial_head && i < spatial_head->input_shapes.size() && spatial_head->input_shapes[i].size() == 3)
                channels = Known(spatial_head->input_shapes[i][2]);
            if (section && i < section->input_shapes.size() && section->input_shapes[i].size() == 2 &&
                (layer.type == T::Conv1D || IsSequenceSectionBatchNorm(*section, i)))
                channels = Known(section->input_shapes[i][1]);
            if (on_paths_ && layer.input_shape.size() == 2 &&
                (layer.type == T::Conv1D || BuildsSequenceBatchNorm(config_, i)))
                channels = Known(layer.input_shape[1]);
            if (spatial::SqueezesSequenceSteps(layer.type, layer.input_shape)) channels = Known(layer.input_shape[1]);

            Width width = InputWidth(layer);
            if (const auto rows = i == 0 ? ChainRowsAsSteps(config_) : std::vector<size_t>{}; !rows.empty()) {
                module += 2;
                width = channels = Known(rows[1]);
            }
            if (section && layer.type == T::Conv1D && i == section->open_index) ++module;

            CutUnit& unit = contract_.units[u];
            const LayerState state = StateOf(config_, layer, width, channels);
            unit.state_known = state.known;
            for (const auto& [name, shape] : state.tensors) {
                CutState tensor;
                tensor.name = "layer" + std::to_string(module) + "." + name;
                tensor.shape = shape;
                if (layer.type == T::BatchNorm && name.rfind("running_", 0) == 0) {
                    tensor.role = ModelStateRole::Statistic;
                } else if (IsFrozen(layer)) {
                    tensor.role = ModelStateRole::Frozen;
                }
                unit.state.push_back(std::move(tensor));
            }
            if (TiesEmbeddingTable(layer)) {
                if (!embedding)
                    throw std::invalid_argument("'" + layer.name +
                                                "' shares an Embedding's table, and no Embedding is before it");
                unit.tied_to = embedding;
            }
            if (layer.type == T::Embedding) embedding = u;
            ++module;
        }
    }

    Width InputWidth(const CompiledLayer& layer) const {
        if (layer.input_shape.empty()) return std::nullopt;
        // In a plain stack a Dense or Batch Norm on [steps, features] takes
        // the whole sample or one step, as the layers around it decide in the
        // builder; the compiled layer does not say which. On sequence paths it
        // takes one step.
        const bool row_layer = layer.type == T::Dense || layer.type == T::BatchNorm;
        if (row_layer && layer.input_shape.size() > 1 && !on_paths_) return std::nullopt;
        return Known(layer.input_shape.back());
    }

    // ---- values

    Flow& FlowFor(CutValueKind kind, std::optional<size_t> from, size_t output, const std::string& part) {
        for (auto& flow : flows_)
            if (flow.value.kind == kind && flow.value.from_unit == from && flow.value.output == output &&
                flow.value.part == part)
                return flow;
        Flow flow;
        flow.value.kind = kind;
        flow.value.from_unit = from;
        flow.value.output = output;
        flow.value.part = part;
        if (kind == CutValueKind::Lengths) {
            flow.value.dtype = DataType::Int32;
            flow.value.sample_shape = std::vector<size_t>{};
        }
        flows_.push_back(std::move(flow));
        return flows_.back();
    }

    CutValueKind OutputKind(size_t unit) const {
        const T type = contract_.units[unit].type;
        return type == T::TensorCompare || type == T::TensorLogicalMask ? CutValueKind::Mask : CutValueKind::Activation;
    }

    void ReadOutput(size_t from, size_t output, CutValueKind kind, const Reader& reader) {
        Flow& flow = FlowFor(kind, from, output, {});
        const Source& source = sources_[from];
        if (source.layer) {
            flow.value.sample_shape = KnownShape(source.layer->output_shape);
        } else if (const auto shapes = config_.graph_op_output_shapes.find(source.node->node_id);
                   shapes != config_.graph_op_output_shapes.end() && output < shapes->second.size()) {
            flow.value.sample_shape = KnownShape(shapes->second[output]);
        }
        // An extension's output is held to its shape, not to its type.
        const T type = contract_.units[from].type;
        if (type != T::PluginCustom)
            flow.value.dtype = type == T::MonotonicAlignment ? DataType::Int32 : DataType::Float32;
        flow.readers.push_back(reader);
    }

    void ReadBatch(CutValueKind kind, const std::string& part, const Reader& reader) {
        Flow& flow = FlowFor(kind, std::nullopt, 0, part);
        if (kind != CutValueKind::Lengths)
            if (const CompiledFieldPin* field = config_.FieldNamed(part)) {
                flow.value.dtype = field->dtype;
                flow.value.sample_shape = KnownShape(field->sample_shape);
            }
        const bool features = part == kInputPart || (part == kSpeechAudioField && UsesSoundTargets(config_));
        if (kind == CutValueKind::Input && features) flow.value.sample_shape = KnownShape(config_.input_shape);
        flow.readers.push_back(reader);
    }

    // Whether the unit's backward pass gives its input `slot` a gradient.
    bool GivesGradient(size_t unit, size_t slot) const {
        switch (contract_.units[unit].type) {
            case T::MonotonicAlignment:
            case T::DurationAverage:
            case T::TensorCompare:
            case T::TensorLogicalMask: return false;
            case T::LengthRegulator: return slot == 0;  // not its durations
            case T::ApplyMask:  // the sound's only from another Apply Mask
                return slot == 0 || sources_[unit].layer->parameters.at(kSoundGradientParameter) == "true";
            default: return true;
        }
    }

    void AddStackFlows() {
        ReadBatch(CutValueKind::Input, kInputPart, {0, 0, false});
        for (size_t u = 1; u < sources_.size(); ++u) ReadOutput(u - 1, 0, OutputKind(u - 1), {u, 0, GivesGradient(u, 0)});
    }

    struct Origin {
        std::optional<size_t> unit;  // empty: the batch's `part`
        size_t output = 0;
        std::string part;
    };

    // Where a pin's value is made: followed back through the nodes that pass
    // it on (the data steps, an Output) to a unit or to the batch.
    Origin OriginOf(int node_id, int pin_id) const {
        const CompiledGraphPlan& plan = config_.graph_plan;
        for (size_t hops = 0; hops <= plan.nodes.size(); ++hops) {
            if (const auto unit = unit_of_node_.find(node_id); unit != unit_of_node_.end()) {
                const auto& pins = sources_[unit->second].node->output_pin_ids;
                const auto pin = std::find(pins.begin(), pins.end(), pin_id);
                if (pin == pins.end()) break;
                return {unit->second, static_cast<size_t>(pin - pins.begin()), {}};
            }
            // The Data Loader's parts, and a Pitch node's two of its own.
            for (const auto& field : config_.fields)
                if (plan.NodeOf(field) == node_id && field.pin_id == pin_id) return {std::nullopt, 0, field.name};
            if (node_id == plan.data_node_id)
                return {std::nullopt, 0, pin_id == plan.label_pin_id ? kLabelsPart : kInputPart};
            const auto edge = std::find_if(plan.edges.begin(), plan.edges.end(),
                                           [node_id](const CompiledGraphEdge& e) { return e.to_node_id == node_id; });
            if (edge == plan.edges.end()) break;
            node_id = edge->from_node_id;
            pin_id = edge->from_pin_id;
        }
        throw std::invalid_argument("the compiled plan does not say what gives pin " + std::to_string(pin_id) +
                                    " of node " + std::to_string(node_id));
    }

    void AddGraphFlows() {
        for (size_t u = 0; u < sources_.size(); ++u) {
            const CompiledGraphNode& node = *sources_[u].node;  // a unit of a graph is a node of its plan
            for (const auto& edge : config_.graph_plan.edges) {
                if (edge.to_node_id != node.node_id) continue;
                const auto& pins = node.input_pin_ids;
                const size_t slot =
                    static_cast<size_t>(std::find(pins.begin(), pins.end(), edge.to_pin_id) - pins.begin());
                const Origin origin = OriginOf(edge.from_node_id, edge.from_pin_id);
                if (origin.unit) {
                    ReadOutput(*origin.unit, origin.output, OutputKind(*origin.unit), {u, slot, GivesGradient(u, slot)});
                } else {
                    ReadBatch(CutValueKind::Input, origin.part, {u, slot, false});
                }
            }
        }
    }

    void ReadLengths(size_t unit, const std::string& part) {
        contract_.units[unit].reads_lengths = true;
        ReadBatch(CutValueKind::Lengths, part, {unit, 0, false});
    }

    void AddLengths() {
        const auto input = LayersSequenceLengthsInput(config_);
        const auto made_by = LayersMadeSequenceLengthsBy(config_);
        const auto fields = FieldsReachingLayers(config_);
        const auto text = FieldIndex(config_, kSpeechTextField);
        for (const auto& [i, unit] : unit_of_layer_) {
            const CompiledLayer& layer = config_.layers[i];
            if (layer.type == T::CrossAttention) continue;  // two input slots below
            if (input[i]) ReadLengths(unit, config_.HasFields() ? config_.fields[*input[i]].name : kInputPart);
            if (made_by[i]) {
                contract_.units[unit].reads_lengths = true;
                FlowFor(CutValueKind::Lengths, unit_of_layer_.at(*made_by[i]), 0, config_.layers[*made_by[i]].frames_part)
                    .readers.push_back({unit, 0, false});
            }
            // The layers that take the tokens' or the frames' lengths by
            // slot, as RouteSequenceLengths gives them.
            if (layer.type == T::MonotonicAlignment) {
                for (const char* part : {kSpeechTextField, kSpeechAudioField})
                    if (config_.FieldNamed(part)) ReadLengths(unit, part);
            } else if (layer.type == T::DurationAverage) {
                if (text) ReadLengths(unit, kSpeechTextField);
            } else if (layer.type == T::ApplyMask) {
                if (config_.FieldNamed(kSoundPart)) ReadLengths(unit, kSoundPart);
            } else if (MakesSequenceLengths(config_, i)) {
                const auto& reaching = fields[i];
                const bool reads_text = text && std::find(reaching.begin(), reaching.end(), *text) != reaching.end();
                if (reads_text || !reaching.empty())
                    ReadLengths(unit, config_.fields[reads_text ? *text : reaching.front()].name);
                ReadLengths(unit, layer.frames_part);
            }
        }
        for (const auto& cross : CrossAttentionLengthInputs(config_)) {
            if (!cross.refusal.empty()) throw std::invalid_argument(cross.refusal);
            const auto unit = unit_of_layer_.at(cross.layer);
            contract_.units[unit].reads_lengths = true;
            const auto read = [&](const SequenceLengthsDomain& source, size_t pin) {
                const auto& part = config_.HasFields() ? config_.fields[source.field].name : kInputPart;
                if (source.made_by)
                    FlowFor(CutValueKind::Lengths, unit_of_layer_.at(*source.made_by), 0, part)
                        .readers.push_back({unit, pin, false});
                else
                    ReadBatch(CutValueKind::Lengths, part, {unit, pin, false});
            };
            read(cross.key, 1);
            read(cross.value, 2);
        }
    }

    void AddLosses() {
        const std::vector<CompiledLoss> losses = RunLosses(config_);
        for (size_t l = 0; l < losses.size(); ++l) {
            const CompiledLoss& compiled = losses[l];
            CutLoss loss;
            loss.type = TrainingConfiguration::LossNameOf(compiled.type, compiled.extension_name);
            loss.label = compiled.label.empty() ? loss.type : compiled.label;
            loss.weight = compiled.weight;

            Origin prediction{sources_.size() - 1, 0, {}};
            if (config_.RunsOnGraphRuntime()) {
                const auto& edges = config_.graph_plan.edges;
                const auto edge = std::find_if(edges.begin(), edges.end(), [&compiled](const CompiledGraphEdge& e) {
                    return e.to_node_id == compiled.node_id && e.to_pin_id == compiled.prediction_pin_id;
                });
                if (edge != edges.end()) prediction = OriginOf(edge->from_node_id, edge->from_pin_id);
                if (edge == edges.end() || !prediction.unit)
                    throw std::invalid_argument("'" + loss.label + "' reads no layer's output");
            }
            loss.prediction_unit = loss.unit = *prediction.unit;

            const CompiledLoss::MadeTarget& made = compiled.target_made_by;
            if (made) {
                const Origin target = OriginOf(made.node_id, made.pin_id);
                loss.target_unit = target.unit;
                loss.unit = (std::max)(loss.unit, target.unit.value_or(0));
                ReadOutput(target.unit.value(), target.output, CutValueKind::Target, {loss.unit, l, false});
            } else {
                loss.target_part = compiled.target_part.empty() ? kLabelsPart : compiled.target_part;
                ReadBatch(CutValueKind::Target, loss.target_part, {loss.unit, l, false});
                if (loss.target_part == kLabelsPart) DescribeLabels(compiled);
            }
            ReadOutput(loss.prediction_unit, prediction.output, OutputKind(loss.prediction_unit), {loss.unit, l, true, true});

            loss.reads_target_lengths = compiled.target_padded && LossReadsTargetLengths(compiled.type);
            if (loss.reads_target_lengths)  // made durations are padded as the text is
                ReadBatch(CutValueKind::Lengths, made ? std::string(kSpeechTextField) : loss.target_part,
                          {loss.unit, l, false});
            if (compiled.type != T::PluginCustom)
                loss.needs_whole_batch = IsMetricLearningLossType(compiled.type) || IsTimeToEventLossType(compiled.type);
            loss.needs_reference_model = compiled.type == T::PreferencePairLoss;
            contract_.losses.push_back(std::move(loss));
        }
    }

    // Only where the batch's own contract says how the labels come
    // (dataset_batcher.h, cox_loss.h): class labels are ids or one-hot rows.
    void DescribeLabels(const CompiledLoss& loss) {
        CutValue& labels = FlowFor(CutValueKind::Target, std::nullopt, 0, kLabelsPart).value;
        if (IsTimeToEventLossType(loss.type)) {
            labels.dtype = DataType::Float32;
            labels.sample_shape = std::vector<size_t>{2};
        } else if (config_.sequence_batch.enabled) {
            labels.dtype = DataType::Int64;
        }
    }

    // Whether the unit or anything its gradient reaches trains; an
    // extension's parameters are taken to, unless it is frozen.
    std::vector<bool> TrainsUpTo() const {
        std::vector<bool> trains(sources_.size(), false);
        for (size_t u = 0; u < trains.size(); ++u) {
            const CutUnit& unit = contract_.units[u];
            trains[u] = (!unit.state_known && !IsFrozen(*sources_[u].layer)) || (unit.tied_to && trains[*unit.tied_to]) ||
                        std::any_of(unit.state.begin(), unit.state.end(),
                                    [](const CutState& s) { return s.role == ModelStateRole::Trainable; });
            for (const Flow& flow : flows_) {
                const auto& from = flow.value.from_unit;
                if (!from || *from >= u || !trains[*from]) continue;
                for (const Reader& reader : flow.readers)
                    if (reader.unit == u && reader.gives_gradient && !reader.loss) trains[u] = true;
            }
        }
        return trains;
    }

    void AddCuts() {
        const std::vector<bool> trains = TrainsUpTo();
        for (size_t cut = 1; cut < sources_.size(); ++cut) {
            CutPoint point;
            point.before_unit = cut;
            for (const Flow& flow : flows_) {
                const auto& from = flow.value.from_unit;
                if (from && *from >= cut) continue;
                CutValue value = flow.value;
                std::set<size_t> readers;
                for (const Reader& reader : flow.readers) {
                    if (reader.unit < cut) continue;
                    readers.insert(reader.unit);
                    if (reader.gives_gradient && from && trains[*from]) value.gradient_returns = true;
                }
                if (readers.empty()) continue;
                value.read_by.assign(readers.begin(), readers.end());
                point.crossing.push_back(std::move(value));
            }
            contract_.cuts.push_back(std::move(point));
        }
    }

    void AddStep() {
        CutStep& step = contract_.step;
        step.optimizer = config_.GetOptimizerName();
        step.grad_clip_norm = config_.grad_clip_norm;
        step.grad_accum_steps = training_contract::ClampGradientAccumulationSteps(config_.grad_accum_steps);
        step.lr_schedule = config_.lr_schedule;
        step.scheduler_node = config_.scheduler.has_value();
        step.weight_decay = config_.weight_decay;
        step.weight_decay_exclude = config_.weight_decay_exclude;
        step.regularization_l1 = config_.regularization_l1;
        step.regularization_l2 = config_.regularization_l2;
    }

    void AddFingerprint() {
        Json model;
        model["input"] = Json::array({config_.input_shape, config_.sequence_input_shape, config_.input_size});
        for (const Source& source : sources_) {
            Json unit;
            unit["type"] = static_cast<int>(source.layer ? source.layer->type : source.node->type);
            unit["parameters"] = source.layer ? source.layer->parameters : source.node->parameters;
            if (const CompiledLayer* l = source.layer) {
                unit["fields"] = Json::array({l->units, l->filters, l->kernel_size, l->stride, l->padding, l->pool_size,
                                              l->eps, l->momentum, l->dropout_rate, l->negative_slope, l->alpha,
                                              l->in_channels, l->output_padding, l->scale_factor, l->upsample_mode});
                unit["shapes"] = Json::array({l->input_shape, l->output_shape});
                unit["dims"] = l->dims;
                unit["extension"] = Json::array({l->extension_type_id, l->extension_version});
                unit["frames_part"] = l->frames_part;
            }
            model["units"].push_back(std::move(unit));
        }
        for (const Flow& flow : flows_) {
            const CutValue& value = flow.value;
            const Json from = value.from_unit ? Json(*value.from_unit) : Json(nullptr);
            for (const Reader& reader : flow.readers)
                model["links"].push_back(Json::array(
                    {static_cast<int>(value.kind), from, value.output, value.part, reader.unit, reader.slot}));
        }
        for (const CompiledLoss& loss : RunLosses(config_))
            model["losses"].push_back(Json::array({static_cast<int>(loss.type), loss.params, loss.weight,
                                                   loss.extension_type_id, loss.extension_version}));
        Sha256Hasher hasher;
        std::string error;
        // A setting may hold bytes that are not UTF-8 (a file name).
        if (!hasher.Update(model.dump(-1, ' ', false, Json::error_handler_t::replace), error) ||
            !hasher.Finish(contract_.model_fingerprint, error))
            throw std::runtime_error("the model's fingerprint could not be made: " + error);
    }

    void AddUnknown() {
        auto& unknown = contract_.unknown;
        for (const CutUnit& unit : contract_.units) {
            const std::string who = "'" + unit.name + "' (" + unit.id + ")";
            if (!unit.state_known) unknown.push_back(who + ": its parameters are known only to the built layer");
            if (!unit.draws_random || !unit.updates_statistics)
                unknown.push_back(who + ": an extension does not say whether it draws random numbers or keeps statistics");
            for (const CutState& state : unit.state)
                if (!state.shape) unknown.push_back(who + ": the shape of " + state.name + " is not in the compiled graph");
        }
        for (const Flow& flow : flows_) {
            const CutValue& value = flow.value;
            if (value.dtype && value.sample_shape) continue;
            const std::string what = value.from_unit ? "the output of '" + contract_.units[*value.from_unit].name + "'"
                                                     : "the batch's " + value.part;
            const char* missing = value.dtype ? "shape" : value.sample_shape ? "type" : "type and shape";
            unknown.push_back(what + ": its " + missing + " is not in the compiled graph");
        }
        for (const CutLoss& loss : contract_.losses)
            if (!loss.needs_whole_batch)
                unknown.push_back("'" + loss.label +
                                  "': an extension loss does not say whether it compares the batch's rows");
    }

    const TrainingConfiguration& config_;
    const bool on_paths_;  // 1-D layers run batch first, each on its own path
    ModelCutContract contract_;
    std::vector<Source> sources_;  // one per unit
    std::map<size_t, size_t> unit_of_layer_;
    std::map<int, size_t> unit_of_node_;
    std::vector<Flow> flows_;      // in the order they are first read
};

// ----------------------------------------------------------------- answers

void Refuse(CutAnswer& answer, std::string reason) {
    answer.verdict = CutVerdict::No;
    answer.reasons.push_back(std::move(reason));
}

void Mind(CutAnswer& answer, std::string reason) {
    if (answer.verdict == CutVerdict::Yes) answer.verdict = CutVerdict::WithCare;
    answer.reasons.push_back(std::move(reason));
}

std::string Quoted(const CutUnit& unit) { return "'" + unit.name + "'"; }

// -------------------------------------------------------------------- JSON

template <class E>
using Names = std::vector<std::pair<E, const char*>>;

const Names<ModelStateRole> kRoleNames = {{ModelStateRole::Trainable, "trainable"},
                                          {ModelStateRole::Statistic, "statistic"},
                                          {ModelStateRole::Frozen, "frozen"}};
const Names<DataType> kTypeNames = {{DataType::Float32, "float32"},
                                    {DataType::Float64, "float64"},
                                    {DataType::Int32, "int32"},
                                    {DataType::Int64, "int64"},
                                    {DataType::UInt8, "uint8"}};
const Names<CutValueKind> kKindNames = {{CutValueKind::Input, "input"},
                                        {CutValueKind::Activation, "activation"},
                                        {CutValueKind::Mask, "mask"},
                                        {CutValueKind::Target, "target"},
                                        {CutValueKind::Lengths, "lengths"}};

// The fields a reader must know, by path. The others are for people.
const std::set<std::string> kRequiredFields = {
    "model_fingerprint", "engine_version", "units", "cuts", "losses", "step",
    "units.id", "units.stable_id", "units.type", "units.extension_type_id", "units.extension_version",
    "units.reads_lengths", "units.makes_lengths", "units.draws_random", "units.updates_statistics",
    "units.rescales_weights", "units.state_known", "units.state", "units.tied_to",
    "units.state.name", "units.state.role", "units.state.dtype", "units.state.shape",
    "cuts.before_unit", "cuts.crossing",
    "cuts.crossing.kind", "cuts.crossing.from_unit", "cuts.crossing.output", "cuts.crossing.part",
    "cuts.crossing.dtype", "cuts.crossing.sample_shape", "cuts.crossing.gradient_returns", "cuts.crossing.read_by",
    "losses.type", "losses.weight", "losses.unit", "losses.prediction_unit", "losses.target_part",
    "losses.target_unit", "losses.reads_target_lengths", "losses.needs_whole_batch", "losses.needs_reference_model",
    "step.optimizer", "step.grad_clip_norm", "step.grad_accum_steps", "step.lr_schedule", "step.scheduler_node",
    "step.weight_decay", "step.weight_decay_exclude", "step.regularization_l1", "step.regularization_l2"};

template <class E>
std::string NameOf(const Names<E>& names, E value) {
    for (const auto& [known, name] : names)
        if (known == value) return name;
    throw std::logic_error("a value of the model cut contract has no name");
}

template <class V>
Json OrNull(const std::optional<V>& value) {
    return value ? Json(*value) : Json(nullptr);
}

// One object of the document and where it is, so that a bad field is named.
class Fields {
public:
    Fields(const Json& object, std::string path) : object_(object), path_(std::move(path)) {
        if (!object_.is_object())
            throw std::invalid_argument(path_.empty() ? std::string("it is not a JSON object")
                                                      : "'" + path_ + "' is not a JSON object");
    }

    template <class V>
    void Get(const char* key, V& value) const {
        const Json& field = At(key);
        try {
            // The conversion alone would take -1 as a huge size and 1.5 as 1.
            bool whole = true;
            if constexpr (std::is_same_v<V, size_t>) {
                whole = field.is_number_unsigned();
            } else if constexpr (std::is_same_v<V, int>) {
                whole = field.is_number_integer();
            } else if constexpr (std::is_same_v<V, std::vector<size_t>>) {
                whole = field.is_array() && std::all_of(field.begin(), field.end(),
                                                        [](const Json& size) { return size.is_number_unsigned(); });
            }
            if (!whole) RefuseField(key);
            field.get_to(value);
        } catch (const Json::exception&) {
            RefuseField(key);
        }
    }
    template <class V>
    void Get(const char* key, std::optional<V>& value) const {
        value.reset();
        if (At(key).is_null()) return;
        V known{};
        Get(key, known);
        value = std::move(known);
    }
    template <class E>
    void Get(const char* key, E& value, const Names<E>& names) const {
        std::string text;
        Get(key, text);
        for (const auto& [known, name] : names) {
            if (text != name) continue;
            value = known;
            return;
        }
        throw std::invalid_argument("'" + Path(key) + "' is '" + text + "', which this Engine does not know");
    }
    std::vector<Fields> List(const char* key) const {
        const Json& list = At(key);
        if (!list.is_array()) RefuseField(key);
        std::vector<Fields> items;
        for (const Json& item : list) items.emplace_back(item, Path(key));
        return items;
    }
    bool IsNull(const char* key) const { return At(key).is_null(); }
    bool Has(const char* key) const { return object_.contains(key); }
    Fields Object(const char* key) const { return {At(key), Path(key)}; }

private:
    std::string Path(const char* key) const { return path_.empty() ? key : path_ + "." + key; }
    [[noreturn]] void RefuseField(const char* key) const {
        throw std::invalid_argument("the field '" + Path(key) + "' does not hold what it should");
    }
    const Json& At(const char* key) const {
        const auto it = object_.find(key);
        if (it == object_.end()) throw std::invalid_argument("the required field '" + Path(key) + "' is missing");
        return *it;
    }

    const Json& object_;
    std::string path_;
};

void RequireUnit(size_t unit, size_t units, const char* what) {
    if (unit >= units)
        throw std::invalid_argument(std::string(what) + " names unit " + std::to_string(unit) + " of " +
                                    std::to_string(units));
}

CutUnit ReadUnit(const Fields& fields, size_t units) {
    CutUnit unit;
    int type = 0;
    fields.Get("id", unit.id);
    fields.Get("stable_id", unit.stable_id);
    if (fields.Has("name")) fields.Get("name", unit.name);
    fields.Get("type", type);
    unit.type = static_cast<gui::NodeType>(type);
    fields.Get("extension_type_id", unit.extension_type_id);
    fields.Get("extension_version", unit.extension_version);
    fields.Get("reads_lengths", unit.reads_lengths);
    fields.Get("makes_lengths", unit.makes_lengths);
    fields.Get("draws_random", unit.draws_random);
    fields.Get("updates_statistics", unit.updates_statistics);
    fields.Get("rescales_weights", unit.rescales_weights);
    fields.Get("state_known", unit.state_known);
    fields.Get("tied_to", unit.tied_to);
    if (unit.tied_to) RequireUnit(*unit.tied_to, units, "'units.tied_to'");
    for (const Fields& entry : fields.List("state")) {
        CutState state;
        entry.Get("name", state.name);
        entry.Get("role", state.role, kRoleNames);
        entry.Get("dtype", state.dtype, kTypeNames);
        entry.Get("shape", state.shape);
        unit.state.push_back(std::move(state));
    }
    return unit;
}

CutValue ReadValue(const Fields& fields, size_t units) {
    CutValue value;
    fields.Get("kind", value.kind, kKindNames);
    fields.Get("from_unit", value.from_unit);
    fields.Get("output", value.output);
    fields.Get("part", value.part);
    if (!fields.IsNull("dtype")) fields.Get("dtype", value.dtype.emplace(), kTypeNames);
    fields.Get("sample_shape", value.sample_shape);
    fields.Get("gradient_returns", value.gradient_returns);
    fields.Get("read_by", value.read_by);
    if (value.from_unit) RequireUnit(*value.from_unit, units, "'cuts.crossing.from_unit'");
    for (const size_t reader : value.read_by) RequireUnit(reader, units, "'cuts.crossing.read_by'");
    return value;
}

CutLoss ReadLoss(const Fields& fields, size_t units) {
    CutLoss loss;
    if (fields.Has("label")) fields.Get("label", loss.label);
    fields.Get("type", loss.type);
    fields.Get("weight", loss.weight);
    fields.Get("unit", loss.unit);
    fields.Get("prediction_unit", loss.prediction_unit);
    fields.Get("target_part", loss.target_part);
    fields.Get("target_unit", loss.target_unit);
    fields.Get("reads_target_lengths", loss.reads_target_lengths);
    fields.Get("needs_whole_batch", loss.needs_whole_batch);
    fields.Get("needs_reference_model", loss.needs_reference_model);
    RequireUnit(loss.unit, units, "'losses.unit'");
    RequireUnit(loss.prediction_unit, units, "'losses.prediction_unit'");
    if (loss.target_unit) RequireUnit(*loss.target_unit, units, "'losses.target_unit'");
    return loss;
}

ModelCutContract ReadContract(const Json& document) {
    ModelCutContract contract;
    const Fields top(document, "");
    const Fields version = top.Object("contract_version");
    version.Get("major", contract.major);
    version.Get("minor", contract.minor);
    if (contract.major != kModelCutContractMajor)
        throw std::invalid_argument("it is version " + std::to_string(contract.major) + "." +
                                    std::to_string(contract.minor) + ", and this Engine reads version " +
                                    std::to_string(kModelCutContractMajor));
    std::vector<std::string> required;
    top.Get("required", required);
    for (const std::string& field : required)
        if (!kRequiredFields.count(field))
            throw std::invalid_argument("it needs the field '" + field + "', which this Engine does not know");

    top.Get("model_fingerprint", contract.model_fingerprint);
    top.Get("engine_version", contract.engine_version);
    if (top.Has("graph_fingerprint")) top.Get("graph_fingerprint", contract.graph_fingerprint);
    if (top.Has("unknown")) top.Get("unknown", contract.unknown);

    const std::vector<Fields> units = top.List("units");
    for (const Fields& fields : units) contract.units.push_back(ReadUnit(fields, units.size()));
    for (const Fields& fields : top.List("cuts")) {
        CutPoint cut;
        fields.Get("before_unit", cut.before_unit);
        if (cut.before_unit != contract.cuts.size() + 1)
            throw std::invalid_argument("'cuts' is not one entry per place between two units, in order");
        for (const Fields& value : fields.List("crossing")) cut.crossing.push_back(ReadValue(value, units.size()));
        contract.cuts.push_back(std::move(cut));
    }
    if (contract.cuts.size() + 1 != units.size())
        throw std::invalid_argument("it has " + std::to_string(units.size()) + " units and " +
                                    std::to_string(contract.cuts.size()) + " cuts, not one cut between two units");
    for (const Fields& fields : top.List("losses")) contract.losses.push_back(ReadLoss(fields, units.size()));

    const Fields step = top.Object("step");
    step.Get("optimizer", contract.step.optimizer);
    step.Get("grad_clip_norm", contract.step.grad_clip_norm);
    step.Get("grad_accum_steps", contract.step.grad_accum_steps);
    step.Get("lr_schedule", contract.step.lr_schedule);
    step.Get("scheduler_node", contract.step.scheduler_node);
    step.Get("weight_decay", contract.step.weight_decay);
    step.Get("weight_decay_exclude", contract.step.weight_decay_exclude);
    step.Get("regularization_l1", contract.step.regularization_l1);
    step.Get("regularization_l2", contract.step.regularization_l2);
    return contract;
}

}  // namespace

bool DescribeModelCuts(const TrainingConfiguration& config, ModelCutContract& contract, std::string& error) {
    contract = {};
    error.clear();
    if (config.rl) {
        error = "a reinforcement learning graph trains its networks with a trainer of its own: it has no model cut "
                "contract";
        return false;
    }
    for (const ValidationIssue& issue : config.issues) {
        if (issue.level != IssueLevel::Error) continue;
        error = "the graph does not compile: " + issue.message;
        return false;
    }
    try {
        contract = Description(config).Describe();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

size_t UnitsBeforeLayer(const TrainingConfiguration& config, size_t layer) {
    const auto first = config.layers.begin();
    return static_cast<size_t>(
        std::count_if(first, first + static_cast<std::ptrdiff_t>((std::min)(layer, config.layers.size())),
                      [](const CompiledLayer& before) { return !IsMarker(before); }));
}

CutAnswer MayRecomputeUnit(const ModelCutContract& contract, size_t index) {
    CutAnswer answer;
    if (index >= contract.units.size()) {
        Refuse(answer, "the model has no unit " + std::to_string(index));
        return answer;
    }
    const CutUnit& unit = contract.units[index];
    if (!unit.draws_random || !unit.updates_statistics) {
        Refuse(answer, Quoted(unit) + " is an extension layer: only its own code says what a second forward pass does");
        return answer;
    }
    if (*unit.draws_random) Mind(answer, Quoted(unit) + " draws random numbers: the second pass must draw the same ones");
    if (*unit.updates_statistics)
        Mind(answer, Quoted(unit) + " updates its running statistics: the second pass must leave them alone");
    if (unit.rescales_weights)
        Mind(answer, Quoted(unit) + " rescales its table in the forward pass: the second pass must leave it alone");
    if (unit.reads_lengths) Mind(answer, Quoted(unit) + " reads each row's length: the second pass needs the same lengths");
    if (unit.makes_lengths) Mind(answer, Quoted(unit) + " makes the lengths later layers read: they must be kept");
    if (unit.tied_to)
        Mind(answer, Quoted(unit) + " reads the table of " + Quoted(contract.units[*unit.tied_to]) +
                         ": it must not change between the two passes");
    for (const CutLoss& loss : contract.losses) {
        if (loss.target_unit == index)
            Mind(answer, Quoted(unit) + " makes the targets of '" + loss.label + "': they must be kept");
        if (loss.needs_reference_model)
            Mind(answer, "'" + loss.label + "' runs several forward passes a step: each has its own values and random numbers");
    }
    return answer;
}

CutAnswer MayCutBetweenMachines(const ModelCutContract& contract, size_t before_unit) {
    CutAnswer answer;
    const auto& units = contract.units;
    if (before_unit == 0 || before_unit >= units.size()) {
        Refuse(answer, "there is no cut before unit " + std::to_string(before_unit));
        return answer;
    }
    for (size_t u = before_unit; u < units.size(); ++u)
        if (units[u].tied_to && *units[u].tied_to < before_unit)
            Refuse(answer, Quoted(units[u]) + " shares the table of " + Quoted(units[*units[u].tied_to]) +
                               ": both must be in one part");

    size_t tensors = 0;
    bool lengths = false;
    for (const CutValue& value : contract.cuts[before_unit - 1].crossing) {
        lengths = lengths || value.kind == CutValueKind::Lengths;
        if (value.kind == CutValueKind::Lengths || value.kind == CutValueKind::Target) continue;
        ++tensors;
        if (value.dtype && value.sample_shape) continue;
        Refuse(answer, (value.from_unit ? "the output of " + Quoted(units[*value.from_unit]) : "the batch's " + value.part) +
                           " crosses here, and its type or shape is not known");
    }
    if (tensors > 1) Mind(answer, std::to_string(tensors) + " tensors cross here");
    if (lengths) Mind(answer, "the rows' lengths are read after the cut: they must be sent too");

    bool loss_before = false, loss_after = false;
    for (const CutLoss& loss : contract.losses) {
        (loss.unit < before_unit ? loss_before : loss_after) = true;
        if (loss.needs_reference_model)
            Refuse(answer, "'" + loss.label + "' runs several forward passes a step and a second, frozen model");
        if (!loss.needs_whole_batch) {
            Mind(answer, "'" + loss.label + "' is an extension loss: it may need the whole batch at once");
        } else if (*loss.needs_whole_batch) {
            Mind(answer, "'" + loss.label + "' compares the batch's rows: its part needs the whole batch at once");
        }
    }
    if (loss_before && loss_after) Mind(answer, "both sides have a loss: the run's loss is their sum");
    for (const CutUnit& unit : units)
        if (!unit.extension_type_id.empty())
            Mind(answer, Quoted(unit) + " is an extension layer: its machine needs the same version of it");
    for (size_t u = before_unit; u < units.size(); ++u) {
        if (!units[u].draws_random.value_or(true)) continue;
        Mind(answer, Quoted(units[u]) + " draws random numbers after the cut: on one machine they follow the first part's");
        break;
    }

    const CutStep& step = contract.step;
    if (step.grad_clip_norm > 0.0f) Mind(answer, "gradient clipping takes one norm over every part's gradients");
    if (step.grad_accum_steps > 1)
        Mind(answer, "gradients add up over " + std::to_string(step.grad_accum_steps) +
                         " batches: every part must step after the same one");
    if (step.lr_schedule != "none" || step.scheduler_node)
        Mind(answer, "the learning rate follows a schedule: every part must be at the same step of it");
    if (step.weight_decay > 0.0f && step.weight_decay_exclude != "none")
        Mind(answer, "some tensors skip weight decay ('" + step.weight_decay_exclude +
                         "'): every part must leave out the same ones");
    if (step.regularization_l1 > 0.0f || step.regularization_l2 > 0.0f)
        Mind(answer, "the L1 / L2 penalty in the loss is a sum over every part's weights");
    return answer;
}

namespace {

// Why the model's batch must stay whole; empty when it may be cut into pieces.
std::string WholeBatchReason(const TrainingConfiguration& config, const std::vector<size_t>& cut_layers) {
    for (size_t i = 0; i < cut_layers.size(); ++i) {
        if (cut_layers[i] > (i ? cut_layers[i - 1] : 0) && cut_layers[i] < config.layers.size()) continue;
        return "the cuts are not places between the model's " + std::to_string(config.layers.size()) + " layers, in order";
    }
    ModelCutContract contract;
    std::string error;
    if (!DescribeModelCuts(config, contract, error)) return error;
    for (const CutUnit& unit : contract.units) {
        if (!unit.draws_random || !unit.updates_statistics) {
            return Quoted(unit) + " is an extension layer: it does not say whether it draws random numbers or updates "
                                  "statistics, so a piece may not give what its rows give in the whole batch";
        }
        if (*unit.updates_statistics) return Quoted(unit) + " takes its statistics from the whole batch";
    }
    for (const CutLoss& loss : contract.losses) {
        if (loss.needs_reference_model) return "'" + loss.label + "' runs several forward passes a step";
        if (!loss.needs_whole_batch)
            return "'" + loss.label + "' is an extension loss: it does not say whether it needs the whole batch";
        if (*loss.needs_whole_batch) return "'" + loss.label + "' compares the batch's rows: it needs the whole batch";
    }
    const size_t before_last_part = cut_layers.empty() ? 0 : UnitsBeforeLayer(config, cut_layers.back());
    for (size_t unit = 0; unit < before_last_part; ++unit) {
        const CutAnswer again = MayRecomputeUnit(contract, unit);
        if (again.verdict != CutVerdict::Yes)
            return "a part before the last runs a piece forward again before its backward, and " + again.reasons.front();
    }
    return {};
}

}  // namespace

BatchPieces PiecesOfBatch(const TrainingConfiguration& config, const std::vector<size_t>& cut_layers, size_t asked) {
    BatchPieces answer;
    if (asked <= 1) return answer;
    answer.one_piece_reason = config.batch_size <= 1 ? "the batch has one row" : WholeBatchReason(config, cut_layers);
    if (answer.one_piece_reason.empty()) answer.pieces = asked;
    return answer;
}

size_t RowsPerPiece(size_t batch_size, size_t pieces) {
    return (std::max<size_t>)(1, batch_size / pieces + (batch_size % pieces != 0));
}

std::string ModelCutContractToJson(const ModelCutContract& contract) {
    Json units = Json::array(), cuts = Json::array(), losses = Json::array();
    for (const CutUnit& unit : contract.units) {
        Json state = Json::array();
        for (const CutState& tensor : unit.state)
            state.push_back(Json::object({{"name", tensor.name},
                                          {"role", NameOf(kRoleNames, tensor.role)},
                                          {"dtype", NameOf(kTypeNames, tensor.dtype)},
                                          {"shape", OrNull(tensor.shape)}}));
        units.push_back(Json::object({{"id", unit.id},
                                      {"stable_id", unit.stable_id},
                                      {"name", unit.name},
                                      {"type", static_cast<int>(unit.type)},
                                      {"extension_type_id", unit.extension_type_id},
                                      {"extension_version", unit.extension_version},
                                      {"reads_lengths", unit.reads_lengths},
                                      {"makes_lengths", unit.makes_lengths},
                                      {"draws_random", OrNull(unit.draws_random)},
                                      {"updates_statistics", OrNull(unit.updates_statistics)},
                                      {"rescales_weights", unit.rescales_weights},
                                      {"state_known", unit.state_known},
                                      {"state", state},
                                      {"tied_to", OrNull(unit.tied_to)}}));
    }
    for (const CutPoint& cut : contract.cuts) {
        Json crossing = Json::array();
        for (const CutValue& value : cut.crossing)
            crossing.push_back(
                Json::object({{"kind", NameOf(kKindNames, value.kind)},
                              {"from_unit", OrNull(value.from_unit)},
                              {"output", value.output},
                              {"part", value.part},
                              {"dtype", value.dtype ? Json(NameOf(kTypeNames, *value.dtype)) : Json(nullptr)},
                              {"sample_shape", OrNull(value.sample_shape)},
                              {"gradient_returns", value.gradient_returns},
                              {"read_by", value.read_by}}));
        cuts.push_back(Json::object({{"before_unit", cut.before_unit}, {"crossing", crossing}}));
    }
    for (const CutLoss& loss : contract.losses)
        losses.push_back(Json::object({{"label", loss.label},
                                       {"type", loss.type},
                                       {"weight", loss.weight},
                                       {"unit", loss.unit},
                                       {"prediction_unit", loss.prediction_unit},
                                       {"target_part", loss.target_part},
                                       {"target_unit", OrNull(loss.target_unit)},
                                       {"reads_target_lengths", loss.reads_target_lengths},
                                       {"needs_whole_batch", OrNull(loss.needs_whole_batch)},
                                       {"needs_reference_model", loss.needs_reference_model}}));
    const CutStep& step = contract.step;
    Json document;
    document["contract_version"] = {{"major", contract.major}, {"minor", contract.minor}};
    document["required"] = kRequiredFields;
    document["model_fingerprint"] = contract.model_fingerprint;
    document["graph_fingerprint"] = contract.graph_fingerprint;
    document["engine_version"] = contract.engine_version;
    document["units"] = std::move(units);
    document["cuts"] = std::move(cuts);
    document["losses"] = std::move(losses);
    document["step"] = {{"optimizer", step.optimizer},
                        {"grad_clip_norm", step.grad_clip_norm},
                        {"grad_accum_steps", step.grad_accum_steps},
                        {"lr_schedule", step.lr_schedule},
                        {"scheduler_node", step.scheduler_node},
                        {"weight_decay", step.weight_decay},
                        {"weight_decay_exclude", step.weight_decay_exclude},
                        {"regularization_l1", step.regularization_l1},
                        {"regularization_l2", step.regularization_l2}};
    document["unknown"] = contract.unknown;
    return document.dump(2, ' ', false, Json::error_handler_t::replace);
}

bool ModelCutContractFromJson(const std::string& text, ModelCutContract& contract, std::string& error) {
    contract = {};
    error.clear();
    try {
        const Json document = Json::parse(text, nullptr, /*allow_exceptions=*/false);
        if (document.is_discarded()) throw std::invalid_argument("it is not JSON");
        contract = ReadContract(document);
        return true;
    } catch (const std::exception& e) {
        error = std::string("The model cut contract was refused: ") + e.what();
        return false;
    }
}

}  // namespace cyxwiz
