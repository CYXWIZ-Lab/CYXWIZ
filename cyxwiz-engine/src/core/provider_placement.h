#pragma once

// Which layers a native neural provider runs (TOFIX232). The requests are
// built with the backend's request builders (cyxwiz/neural_provider_dispatch.h),
// the same ones each layer uses at run time, from the compiled shapes; the
// registry is asked for the device given (the run's bound device for the
// executable plan, the active device for the Compile report).

#include "attention_node_configuration.h"
#include "backend_placement_capabilities.h"
#include "execution_device_context.h"
#include "graph_compiler.h"
#include "recurrent_configuration_policy.h"
#include "sequence_length_readers.h"
#include "spatial_layer_shapes.h"
#include "spatial_sequential_head.h"
#include "transformer_configuration_policy.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <cctype>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

namespace provider_placement_detail {

inline std::string Param(const CompiledLayer& layer, const char* key) {
    const auto it = layer.parameters.find(key);
    return it == layer.parameters.end() ? std::string() : it->second;
}

inline size_t SizeParam(const CompiledLayer& layer, const char* key, size_t fallback) {
    try {
        const std::string value = Param(layer, key);
        if (value.empty()) return fallback;
        const int parsed = std::stoi(value);
        return parsed > 0 ? static_cast<size_t>(parsed) : fallback;
    } catch (...) {
        return fallback;
    }
}

inline bool BoolParam(const CompiledLayer& layer, const char* key) {
    const std::string value = Param(layer, key);
    return value == "true" || value == "1";
}

inline void AddPair(std::vector<NeuralOpRequest>& requests, NeuralOp forward, NeuralOp backward,
                    const NeuralDeviceTarget& target, const RecurrentProviderShape& shape) {
    requests.push_back(RecurrentProviderRequest(forward, target, shape));
    requests.push_back(RecurrentProviderRequest(backward, target, shape));
}

// LSTM / GRU / RNN as ModelBuilder builds them: batch-first, a zero starting
// state. A bidirectional layer runs each direction and level as a
// single-layer child (deeper levels read 2 * hidden features; its dropout
// sits between the children). A stacked unidirectional layer with dropout
// trains on ArrayFire, which drops between its levels: the layer asks no
// provider then (RecurrentLayerAsksProvider), so neither does the placement.
inline std::vector<NeuralOpRequest> RecurrentRequests(const TrainingConfiguration& config,
                                                      const CompiledLayer& layer,
                                                      const NeuralDeviceTarget& target) {
    if (layer.input_shape.size() != 2) return {};
    NeuralOp forward = NeuralOp::LstmForward;
    NeuralOp backward = NeuralOp::LstmBackward;
    RecurrentProviderShape shape;
    if (layer.type == gui::NodeType::GRU) {
        forward = NeuralOp::GruForward;
        backward = NeuralOp::GruBackward;
    } else if (layer.type == gui::NodeType::RNN) {
        forward = NeuralOp::RnnForward;
        backward = NeuralOp::RnnBackward;
        shape.activation =
            RnnNonlinearity(layer.parameters) == "relu" ? NeuralActivation::Relu : NeuralActivation::Tanh;
    }
    shape.batch = static_cast<size_t>(std::max(1, config.batch_size));
    shape.seq = layer.input_shape[0];
    shape.input = layer.input_shape[1];
    shape.hidden = SizeParam(layer, "hidden_size", 128);
    const size_t levels = SizeParam(layer, "num_layers", 1);
    std::vector<NeuralOpRequest> requests;
    if (!BoolParam(layer, "bidirectional")) {
        if (levels > 1 && RecurrentDropout(layer.parameters) > 0.0f) return {};
        shape.layers = levels;
        AddPair(requests, forward, backward, target, shape);
        return requests;
    }
    shape.layers = 1;
    AddPair(requests, forward, backward, target, shape);
    if (levels > 1) {
        shape.input = 2 * shape.hidden;
        AddPair(requests, forward, backward, target, shape);
    }
    return requests;
}

inline std::optional<std::vector<size_t>> SpatialInputShape(const TrainingConfiguration& config, size_t index) {
    const auto& layer = config.layers[index];
    if (layer.input_shape.size() == 3) return layer.input_shape;
    try {
        const auto head = ResolveSpatialSequentialHead(config);
        if (head && index < head->input_shapes.size() && head->input_shapes[index].size() == 3)
            return head->input_shapes[index];
    } catch (const std::invalid_argument&) {
    }
    return std::nullopt;
}

inline std::vector<NeuralOpRequest> Conv2dRequests(const TrainingConfiguration& config, size_t index,
                                                   const NeuralDeviceTarget& target) {
    const auto& layer = config.layers[index];
    const auto in = SpatialInputShape(config, index);
    if (!in) return {};
    spatial::Geometry g;
    try {
        g = spatial::ResolveGeometry(layer.type, layer.parameters, (*in)[2]);
    } catch (const std::invalid_argument&) {
        return {};
    }
    Conv2dProviderShape shape;
    shape.batch = static_cast<size_t>(std::max(1, config.batch_size));
    shape.height = (*in)[0];
    shape.width = (*in)[1];
    shape.in_channels = (*in)[2];
    shape.out_channels = static_cast<size_t>(g.channels_out);
    shape.kernel = static_cast<size_t>(g.kernel);
    shape.stride = static_cast<size_t>(g.stride);
    shape.padding = static_cast<size_t>(g.padding);
    shape.bias = g.use_bias;
    return {Conv2dProviderRequest(NeuralOp::Conv2dForward, target, shape),
            Conv2dProviderRequest(NeuralOp::Conv2dBackward, target, shape)};
}

// CrossAttention may read more or fewer keys than queries. The compiler
// records shapes by output pin, including separate outputs of Split.
inline size_t CrossAttentionKeys(const TrainingConfiguration& config, const CompiledLayer& layer) {
    if (layer.input_shape.size() != 2) return 0;
    for (const auto& node : config.graph_plan.nodes) {
        if (node.node_id != layer.node_id || node.input_pin_ids.size() < 2) continue;
        for (const auto& edge : config.graph_plan.edges) {
            if (edge.to_node_id != node.node_id || edge.to_pin_id != node.input_pin_ids[1]) continue;
            const auto it = config.output_pin_shapes.find(edge.from_pin_id);
            if (it == config.output_pin_shapes.end() || it->second.size() != 2 ||
                it->second[1] != layer.input_shape[1]) return 0;
            return it->second[0];
        }
        break;
    }
    return 0;
}

// Match the standard masks declared by the runtime modules. CrossAttention
// takes three explicit tensors and does not read a padded batch's lengths.
inline std::vector<NeuralOpRequest> AttentionRequests(const TrainingConfiguration& config,
                                                      const CompiledLayer& layer,
                                                      const NeuralDeviceTarget& target, bool key_lengths) {
    if (layer.input_shape.size() != 2 || !layer.input_shape[0] || !layer.input_shape[1]) return {};
    const size_t embed = layer.input_shape[1];
    TransformerConfiguration c;
    AttentionProviderShape shape;
    shape.batch = static_cast<size_t>(std::max(1, config.batch_size));
    shape.seq = layer.input_shape[0];
    shape.kv_seq = shape.seq;
    if (layer.type == gui::NodeType::CrossAttention) {
        shape.kv_seq = CrossAttentionKeys(config, layer);
        if (!shape.kv_seq) return {};
        try {
            const auto cross = ReadAttentionNodeConfiguration(layer.type, layer.parameters);
            if (static_cast<size_t>(cross.width) != embed) return {};
            c.num_heads = static_cast<size_t>(cross.heads);
            c.dropout = cross.dropout;
        } catch (const std::invalid_argument&) {
            return {};
        }
        key_lengths = false;
    } else if (ResolveTransformerConfiguration(layer.type, layer.parameters, c)) {
        return {};
    }
    if (c.num_heads == 0 || embed % c.num_heads != 0) return {};
    const bool decoder = gui::IsDecoderBlockNode(layer.type);
    shape.heads = c.num_heads;
    shape.kv_heads = c.num_kv_heads > 0 ? c.num_kv_heads : c.num_heads;
    shape.head_dim = embed / c.num_heads;
    shape.causal = decoder || c.causal;
    shape.sliding_window = shape.causal ? c.sliding_window : 0;
    shape.logit_softcap = c.attn_logit_softcap;
    shape.softmax_scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    shape.alibi = c.position_encoding == "alibi";
    shape.training = true;
    shape.attention_dropout = c.dropout;
    shape.dropout_seed = 1;
    shape.key_lengths = key_lengths;
    return {AttentionProviderRequest(NeuralOp::AttentionForward, target, shape),
            AttentionProviderRequest(NeuralOp::AttentionBackward, target, shape)};
}

}  // namespace provider_placement_detail

// The provider requests a training run of config.layers[index] makes (forward
// and backward); empty when the layer never asks a provider or its shapes are
// not known at compile time.
inline std::vector<NeuralOpRequest> ProviderRequestsForLayer(const TrainingConfiguration& config, size_t index,
                                                             const NeuralDeviceTarget& target, bool reads_lengths) {
    if (index >= config.layers.size()) return {};
    const auto& layer = config.layers[index];
    switch (layer.type) {
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN:
            // A layer that reads a padded batch's lengths runs on ArrayFire:
            // the providers run whole sequences (TOFIX242 2.5f, Q24).
            if (reads_lengths) return {};
            return provider_placement_detail::RecurrentRequests(config, layer, target);
        case gui::NodeType::Conv2D:
            return provider_placement_detail::Conv2dRequests(config, index, target);
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::CrossAttention:
        case gui::NodeType::CyxTransformerDecoder:
        case gui::NodeType::TransformerDecoder:
            // Padded keys: the fused kernels take the keys' lengths (TOFIX242
            // 2.5h); a provider that does not declines, and the placement
            // says why.
            return provider_placement_detail::AttentionRequests(config, layer, target, reads_lengths);
        default:
            return {};
    }
}

// Callers placing a whole plan compute the flags once and use the overload above.
inline std::vector<NeuralOpRequest> ProviderRequestsForLayer(const TrainingConfiguration& config, size_t index,
                                                             const NeuralDeviceTarget& target) {
    const bool reads = index < config.layers.size() && RunHasSequenceLengths(config) &&
                       LayersReadingSequenceLengths(config)[index];
    return ProviderRequestsForLayer(config, index, target, reads);
}

struct LayerProviderSelection {
    // The provider that serves every request; null: ArrayFire runs the layer.
    std::shared_ptr<INeuralNetworkProvider> provider;
    // Why, for the placement's explanation. Empty when the layer asks no
    // provider, and when none is offered for it on the device family (the
    // CPU): ArrayFire is the designed path there.
    std::string note;
    // "<name>. <fix>" when no provider serves the device and one can be
    // supplied ("NVIDIA provider not installed. Install the CUDA GPU pack.")
    std::string missing_provider;
    // Why no provider runs the layer, for the placement record: the reason's
    // name (BackendFallbackReasonName) and its plain words with what to do
    // (display names, no ids). Empty when a provider runs it or the layer
    // asks none.
    std::string reason;
    std::string detail;
};

// Whether a layer's shapes are known at compile time, so its provider
// requests can be built before the run (ProviderRequestsForLayer). True for a
// layer that asks no provider.
inline bool LayerProviderShapesKnown(const TrainingConfiguration& config, size_t index) {
    if (index >= config.layers.size()) return true;
    const auto& layer = config.layers[index];
    switch (layer.type) {
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN:
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::CyxTransformerDecoder:
            return layer.input_shape.size() == 2;
        case gui::NodeType::CrossAttention:
            return provider_placement_detail::CrossAttentionKeys(config, layer) != 0;
        case gui::NodeType::Conv2D:
            return provider_placement_detail::SpatialInputShape(config, index).has_value();
        default:
            return true;
    }
}

// The joint Adam step (optimizer_step.h) of `tensors` parameter tensors, as
// the run asks a provider for it.
inline NeuralOpRequest JointAdamRequest(const TrainingConfiguration& config, const NeuralDeviceTarget& target,
                                        size_t tensors) {
    NeuralOpRequest adam;
    adam.op = NeuralOp::AdamStep;
    adam.target = target;
    adam.device_resident = true;
    adam.dtype = DataType::Float32;
    adam.adam_tensors = tensors;
    adam.adam_learning_rate = config.learning_rate;
    adam.adam_bias_correction1 = 1.0f - adam.adam_beta1;
    adam.adam_bias_correction2 = 1.0f - adam.adam_beta2;
    adam.adam_max_norm = config.grad_clip_norm > 0.0f ? config.grad_clip_norm : 0.0f;
    return adam;
}

inline LayerProviderSelection SelectLayerProvider(const std::vector<NeuralOpRequest>& requests) {
    LayerProviderSelection selection;
    if (requests.empty()) return selection;
    auto& registry = NeuralProviderRegistry::Instance();
    const NeuralDeviceTarget& target = requests.front().target;
    const auto serving = registry.ListServing(target);
    if (serving.empty()) {
        // No provider serves the device family: the reason (not built, not
        // installed, another ABI, turned off), with what to do about it
        const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(target, requests.front().op);
        selection.reason = BackendFallbackReasonName(absence.reason);
        selection.detail = absence.Sentence();
        if (absence.fixable) {
            selection.missing_provider = absence.Sentence();
            selection.note = std::string(" No native provider serves the run's device (") +
                             NeuralDevicePlatformName(target.platform) + ", " +
                             BackendFallbackReasonName(absence.reason) + "): " + selection.missing_provider;
        }
        return selection;
    }
    std::shared_ptr<INeuralNetworkProvider> chosen;
    std::string ops;
    for (const auto& request : requests) {
        const auto provider = registry.FindSupporting(request);
        if (!provider) {
            const auto capability = serving.front()->QueryCapability(request);
            selection.note = std::string(" Native provider (") + serving.front()->ProviderId() + ") declined " +
                             NeuralOpName(request.op) + ": " + capability.detail + ".";
            selection.reason = BackendFallbackReasonName(capability.reason);
            std::string who = ComputeProviderDisplayName(serving.front()->ProviderId());
            if (!who.empty()) who[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(who[0])));
            selection.detail = who + " does not take it: " + capability.detail + ".";
            return selection;
        }
        if (!chosen) chosen = provider;
        const std::string op = NeuralOpName(request.op);
        if (ops.find(op) == std::string::npos) ops += (ops.empty() ? "" : ", ") + op;
    }
    selection.provider = chosen;
    selection.note = " Native provider selected for this exact contract (" + ops + "): " + chosen->Version() + ".";
    return selection;
}

// Whether `reason` is a size the Engine's own planners leave to ArrayFire on
// the expected provider's device, because ArrayFire measured faster there
// than the provider's fused small-network kernels: a supervised model's chain
// of Dense layers above its ceiling (dense_chain_plan.h) and a learner's
// networks above their limit (rl/learner_networks.h), both
// dense_chain_above_ceiling. Within the expected path's design: a placement
// for it is no Strict + path blocker, and a run's record shows it as such,
// with its reason, and not as a deviation.
inline bool IsSizeLimitPathReason(const std::string& reason) {
    return reason == BackendFallbackReasonName(BackendFallbackReason::DenseChainAboveCeiling);
}

// Stamps the compute path standard's fields on a placement entry: the
// family, the path the registry of record expects for it on `requested` (the
// device family the run was asked for), the path it is placed on, and, when
// the two differ, why.
inline void StampComputePath(BackendPlacementEntry& placement, GpuOperationFamily family, DeviceType requested,
                             const std::string& planned_path, const std::string& reason = {},
                             const std::string& detail = {}) {
    placement.compute_family = GpuOperationFamilyName(family);
    const DeclaredComputePath* expected = FindDeclaredComputePath(family, requested);
    placement.expected_path = expected ? DeclaredComputePathName(*expected) : "arrayfire";
    placement.expected_path_status = ComputePathStatusName(expected ? expected->status : ComputePathStatus::Shipped);
    placement.planned_path = planned_path;
    placement.path_reason.clear();
    placement.path_detail.clear();
    if (!planned_path.empty() && planned_path != placement.expected_path) {
        placement.path_reason = reason;
        placement.path_detail = detail;
    }
}

// The same for a layer and what the registry answered for it. The one rule
// for a layer of a provider-served family whose shapes are not known before
// the run (shapes_known false, no request could be built): nothing is planned
// for it, so it is no pre-run blocker; it asks its provider at run time and
// the run's record judges it at the end.
inline void StampLayerComputePath(BackendPlacementEntry& placement, gui::NodeType type, DeviceType requested,
                                  const std::vector<NeuralOpRequest>& requests,
                                  const LayerProviderSelection& selection, bool shapes_known, bool reads_lengths = false) {
    using backend_placement::LayerProviderAsk;
    const LayerProviderAsk ask = !requests.empty() ? LayerProviderAsk::Asks
                                 : shapes_known    ? LayerProviderAsk::Never
                                                   : LayerProviderAsk::ShapesUnknown;
    const auto family = backend_placement::OperationFamilyOfLayer(type, ask);
    if (!family) return;
    const DeclaredComputePath* expected = FindDeclaredComputePath(*family, requested);
    const bool expects_provider = expected && ComputePathRunsOnProvider(*expected);
    std::string planned = "arrayfire";
    if (selection.provider) planned = selection.provider->ProviderId();
    else if (ask == LayerProviderAsk::ShapesUnknown && expects_provider) planned.clear();
    StampComputePath(placement, *family, requested, planned, selection.reason, selection.detail);
    if (*family == GpuOperationFamily::Recurrent && reads_lengths && expects_provider && planned == "arrayfire") {
        placement.path_detail = "ArrayFire reads each row's sequence length. The recurrent provider processes "
                                "whole sequences only.";
    }
}

// The Compile report's entry: names the provider when one serves every
// request of the layer; otherwise records why not. A provider failure runs
// the layer's ArrayFire path in a Compatibility run and stops a Strict run.
// type, target: the layer and the device the report is for, for the entry's
// expected compute path. shapes_known: LayerProviderShapesKnown of the layer.
inline void ApplyProviderPlacement(BackendPlacementEntry& placement, gui::NodeType type,
                                   const NeuralDeviceTarget& target, const std::vector<NeuralOpRequest>& requests,
                                   bool shapes_known = true, bool reads_lengths = false) {
    const LayerProviderSelection selection = SelectLayerProvider(requests);
    placement.explanation += selection.note;
    placement.missing_provider = selection.missing_provider;
    StampLayerComputePath(placement, type, target.platform, requests, selection, shapes_known, reads_lengths);
    if (!selection.provider) return;
    placement.expected_backend = std::string("native provider ") + selection.provider->ProviderId();
    placement.fallback_backend = "ArrayFire";
    placement.status = BackendPlacementStatus::Gpu;
    placement.reason_code = BackendPlacementReason::NativeProviderSelected;
}

} // namespace cyxwiz
