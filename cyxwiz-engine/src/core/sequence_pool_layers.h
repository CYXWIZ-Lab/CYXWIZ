#pragma once

// Global Avg / Max Pool over time (Engine 2.0, TOFIX251 251.10a): which layers
// carry a batch-first [N, steps, features] sequence, which global pools pool
// one over time, and what their statistics are. The compiler checks with it,
// the model builder builds with it, sequence_length_readers.h routes the
// lengths with it, Properties and the export read it.
//
// A sequence starts at audio features ([frames, bins] per clip) or at a layer
// that gives one ([N, steps, features]): an Embedding (and the word + POS
// fusion), an LSTM / GRU / RNN with return_sequences, Multi-Head, Linear or
// Cross Attention, a Transformer Encoder or Decoder. Activations, Dropout,
// Layer Norm, Positional Encoding and Time Distributed keep it; any other
// layer ends it. In a graph with branches it follows the graph's edges: an
// element-wise merge (Add, Multiply, Average) or a Concatenate / Split on the
// feature axis keeps it. A global pool fed a sequence pools each feature over
// the steps (SequencePoolModule, batch-first), reading each row's length when
// the run has lengths. The Conv1D section's closing pool runs on [L, C, N]
// (sequence_conv_section.h); a feature map's on [H, W, C, N].

#include "audio_features.h"
#include "global_pool_statistics.h"
#include "graph_compiler.h"
#include "sequence_conv_section.h"
#include "spatial_layer_shapes.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

namespace sequence_pool_detail {

inline bool BoolParameter(const std::map<std::string, std::string>& parameters, const char* key) {
    const auto it = parameters.find(key);
    return it != parameters.end() && (it->second == "true" || it->second == "1");
}

}  // namespace sequence_pool_detail

// The model's input is a sequence: audio features, [frames, bins] per clip
// (before the set is loaded, the feature node says so and the shape is not
// known yet).
inline bool InputIsSequenceSteps(const TrainingConfiguration& config) {
    return ReadsFrameSequences(config) ||
           (config.preprocessing_domain == PreprocessingDomain::Audio && config.audio_preprocessing.has_feature_node &&
            config.input_shape.empty());
}

// What a layer gives given whether a sequence reaches it.
inline bool GivesSequenceSteps(const CompiledLayer& layer, bool steps_in) {
    switch (layer.type) {
        case gui::NodeType::Embedding:
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::CrossAttention:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::CyxTransformerDecoder:
            return true;
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN:
            return sequence_pool_detail::BoolParameter(layer.parameters, "return_sequences");
        case gui::NodeType::Concatenate:
            // The word + POS fusion joins the two embeddings per token
            return sequence_pool_detail::BoolParameter(layer.parameters, "sequence_feature_fusion");
        case gui::NodeType::LayerNorm:
        case gui::NodeType::PositionalEncoding:
        case gui::NodeType::TimeDistributed:
        case gui::NodeType::Identity:
        case gui::NodeType::Softmax:
            return steps_in;
        default:
            return steps_in && spatial::IsShapePreservingLayer(layer.type);
    }
}

namespace sequence_pool_detail {

// A graph operation's output keeps a batch-first [batch, steps, features]
// input's time axis: element-wise merges, and a Concatenate or Split along
// the features (the last axis).
inline bool GraphOperationKeepsSequenceAxis(const CompiledGraphNode& node) {
    switch (node.type) {
        case gui::NodeType::Add:
        case gui::NodeType::Multiply:
        case gui::NodeType::Average:
            return true;
        case gui::NodeType::Concatenate:
        case gui::NodeType::Split: {
            const auto it = node.parameters.find("dim");
            const std::string dim = it == node.parameters.end() ? std::string("1") : it->second;
            return dim == "-1" || dim == "2";
        }
        default:
            return false;
    }
}

}  // namespace sequence_pool_detail

// Carries one fact along the layers in run order and returns what reaches
// each layer: `at_input` at the model's input, `after(i, reaching)` what layer
// i passes on. A linear stack walks config.layers; a graph with branches
// walks its plan's edges (a graph operation passes on what reaches it through
// any input when it keeps the time axis, the data path passes on what reaches
// it). A graph with branches and no plan: nothing reaches any layer.
template <class After>
std::vector<bool> WalkLayerInputs(const TrainingConfiguration& config, bool at_input, After after) {
    std::vector<bool> reaching(config.layers.size(), false);
    if (config.graph_op_node_ids.empty() && config.multi_input_layer_node_ids.empty()) {
        bool carried = at_input;
        for (size_t i = 0; i < config.layers.size(); ++i) {
            reaching[i] = carried;
            carried = after(i, carried);
        }
        return reaching;
    }
    const auto& plan = config.graph_plan;
    if (!plan.available) return reaching;
    std::map<int, size_t> layer_at;
    for (size_t i = 0; i < config.layers.size(); ++i) layer_at[config.layers[i].node_id] = i;
    const auto is_graph_op = [&](int node_id) {
        return std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(), node_id) !=
               config.graph_op_node_ids.end();
    };
    std::map<int, bool> carries;  // node id -> what its outputs carry
    for (const auto& node : plan.nodes) {
        bool has_input = false, carried = false;
        for (const auto& edge : plan.edges) {
            if (edge.to_node_id != node.node_id) continue;
            has_input = true;
            const auto from = carries.find(edge.from_node_id);
            carried = carried || (from != carries.end() && from->second);
        }
        const auto layer = layer_at.find(node.node_id);
        if (layer != layer_at.end()) {
            reaching[layer->second] = carried;
            carries[node.node_id] = after(layer->second, carried);
        } else if (is_graph_op(node.node_id)) {
            carries[node.node_id] = carried && sequence_pool_detail::GraphOperationKeepsSequenceAxis(node);
        } else {
            carries[node.node_id] = has_input ? carried : at_input;
        }
    }
    return reaching;
}

// Whether a batch-first sequence reaches each layer.
inline std::vector<bool> LayersOnSequenceSteps(const TrainingConfiguration& config) {
    return WalkLayerInputs(config, InputIsSequenceSteps(config),
                           [&](size_t i, bool steps) { return GivesSequenceSteps(config.layers[i], steps); });
}

// Layer `index` is a Global Avg / Max Pool that pools a batch-first sequence
// over its steps.
inline bool PoolsSequenceSteps(const TrainingConfiguration& config, size_t index) {
    return index < config.layers.size() && spatial::IsGlobalPoolLayer(config.layers[index].type) &&
           LayersOnSequenceSteps(config)[index];
}

// Layer `index` closes the Conv1D section ([L, C, N]); false when the model
// has no well-formed section (the compiler reports why).
inline bool ClosesSequenceConvSection(const TrainingConfiguration& config, size_t index) {
    try {
        const auto section = ResolveSequenceConvSection(config);
        return section && section->close_index == index;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// The model builder makes layer `index` a SequencePoolModule (a module that
// can take the lengths): a global pool over a sequence's steps, and Global Avg
// Pool's mean + std statistics closing the Conv1D section (time-first, the
// lengths not carried through Conv1D). Conv1D's closing mean and max keep
// their own modules.
inline bool BuildsSequencePoolModule(const TrainingConfiguration& config, size_t index) {
    if (index >= config.layers.size() || !spatial::IsGlobalPoolLayer(config.layers[index].type)) return false;
    if (PoolsSequenceSteps(config, index)) return true;
    const auto& layer = config.layers[index];
    return GivesMeanAndStd(layer.type, layer.parameters) && ClosesSequenceConvSection(config, index);
}

}  // namespace cyxwiz
