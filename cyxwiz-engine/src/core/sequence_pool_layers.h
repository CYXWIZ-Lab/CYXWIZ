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
// Layer Norm, Positional Encoding, Time Distributed, Softmax and Identity keep
// it, and so do Conv1D and Max / Avg Pool 1D (TOFIX251 251.10b: fewer steps,
// each row's own computed from its length) and a Batch Norm inside their
// section (251.10d); any other layer ends it (Dense too: it reads each row's steps as one
// row of values; Time Distributed is the Dense on every step). One table,
// SequenceStepRuleOf, read through SequenceStepRuleAt (which knows the
// section's Batch Norm), says both what keeps the steps and what keeps the
// padded steps out of the real ones (so the lengths pass:
// sequence_length_readers.h).
// In a graph with branches it follows the graph's edges: an
// element-wise merge (Add, Multiply, Average) or a Concatenate / Split on the
// feature axis keeps it. A global pool fed a sequence pools each feature over
// the steps (SequencePoolModule, batch-first), reading each row's length when
// the run has lengths. The Conv1D section's closing pool runs on [L, C, N]
// (SequencePoolModule, time-first, sequence_conv_section.h), reading each
// row's steps after the section's windows; a feature map's on [H, W, C, N].

#include "audio_features.h"
#include "global_pool_statistics.h"
#include "graph_compiler.h"
#include "paired_speech_text.h"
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

// The model's input is a sequence: audio features, [frames, bins] per clip, or
// the raw waveform, [samples, 1] (before the set is loaded the shape is not
// known yet, and audio is a sequence either way).
inline bool InputIsSequenceSteps(const TrainingConfiguration& config) {
    return ReadsFrameSequences(config) ||
           (config.preprocessing_domain == PreprocessingDomain::Audio && config.input_shape.empty());
}

// What a layer does to a batch-first [N, steps, features] sequence (TOFIX251
// 251.10a R10a-1: the one source for the steps walk below and the lengths
// walk, KeepsSequenceAxis in sequence_length_readers.h).
//   starts:     gives a sequence whatever reaches it (a token or sequence layer);
//   keeps:      a sequence in gives the same steps out;
//   rows_apart: no padded step reaches a real one, so each row's length still
//               says which steps are real after it (the lengths pass on).
struct SequenceStepRule {
    bool starts = false, keeps = false, rows_apart = false;
};

inline SequenceStepRule SequenceStepRuleOf(gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    switch (type) {
        // One token or step at a time: the lookup per token.
        case gui::NodeType::Embedding:
        // Non-causal: they read the lengths and mask the padded keys. Causal:
        // a step attends to itself and the steps before it, and the padding is
        // at each row's end, after every real step.
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::TransformerEncoder:
        // Decoder-only blocks: causal self-attention (TransformerDecoderModule).
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::CyxTransformerDecoder:
            return {true, true, true};
        // Its keys and values come from its Key / Value inputs with no mask: a
        // padded key there is attended by the real steps, so the padding is
        // mixed into them and the lengths cannot say what is real after it.
        case gui::NodeType::CrossAttention:
            return {true, true, false};
        // With return_sequences they read the lengths (packed: 0 past each
        // row's length); without, they give the last real step, not steps.
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN: {
            const bool steps = sequence_pool_detail::BoolParameter(parameters, "return_sequences");
            return {steps, steps, steps};
        }
        // Gives frames, not the characters it reads: the token lengths stop
        // there (after it they no longer say which frames are real), and the
        // frames it makes carry lengths of their own (it makes them).
        case gui::NodeType::LengthRegulator:
            return {true, false, false};
        case gui::NodeType::Concatenate: {
            // The word + POS fusion joins the two embeddings per token
            const bool fusion = sequence_pool_detail::BoolParameter(parameters, "sequence_feature_fusion");
            return {fusion, fusion, fusion};
        }
        // Each step on its own: per-step normalisation, a position's vector, a
        // Dense on every step, Softmax over the features (dim -1), element-wise.
        case gui::NodeType::LayerNorm:
        case gui::NodeType::PositionalEncoding:
        case gui::NodeType::TimeDistributed:
        case gui::NodeType::Identity:
        case gui::NodeType::Softmax:
        case gui::NodeType::PReLU:
            return {false, true, true};
        // A window along the steps (the Conv1D section): fewer steps, and each
        // row's own steps after it follow from its length
        // (SequenceLengthAfterWindow). They read their rows' real steps only
        // and write 0 after them, so the padding never reaches a real step.
        case gui::NodeType::Conv1D:
        case gui::NodeType::MaxPool1D:
        case gui::NodeType::AvgPool1D:
            return {false, true, true};
        default:
            // The element-wise activations and Dropout keep each step;
            // anything else (Dense: it reads each row's steps as one row of
            // values) ends the sequence.
            if (spatial::IsShapePreservingLayer(type)) return {false, true, true};
            return {};
    }
}

// Layer `index`'s rule in this model (TOFIX251 251.10d, R10a-1: the one rule
// every walk reads). A Batch Norm inside the Conv1D section normalises each
// channel over the rows' real steps and writes 0 after them
// (SequenceBatchNormModule): it keeps the steps and the lengths. Anywhere
// else it reads each row as one row of values, as the table says.
inline SequenceStepRule SequenceStepRuleAt(const TrainingConfiguration& config, size_t index) {
    const auto& layer = config.layers[index];
    if (layer.type == gui::NodeType::BatchNorm) {
        try {
            const auto section = ResolveSequenceConvSection(config);
            if (section && IsSequenceSectionBatchNorm(*section, index)) return {false, true, true};
        } catch (const std::invalid_argument&) {
        }
    }
    return SequenceStepRuleOf(layer.type, layer.parameters);
}

// What layer `index` gives given whether a sequence reaches it.
inline bool GivesSequenceSteps(const TrainingConfiguration& config, size_t index, bool steps_in) {
    const SequenceStepRule rule = SequenceStepRuleAt(config, index);
    return rule.starts || (steps_in && rule.keeps);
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
// it). A merge that broadcasts takes its steps from the inputs that have them
// all: an input of 1 step where the merge has more (a speaker's [1, D] added
// to every token) passes nothing on. A graph with branches and no plan:
// nothing reaches any layer.
// `start_pin` -1: the model's one input, `at_input` at every node without
// inputs. A pin of a source with named parts (TrainingConfiguration::fields,
// TOFIX251 251.13, always a graph): `at_input` only on the edges leaving that
// pin; the source node itself and its other pins carry nothing.
template <class After>
std::vector<bool> WalkLayerInputs(const TrainingConfiguration& config, bool at_input, After after,
                                  int start_pin = -1) {
    std::vector<bool> reaching(config.layers.size(), false);
    if (!config.RunsOnGraphRuntime()) {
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
    // The sample shape an edge carries, where the compiler recorded it.
    std::map<int, const CompiledGraphNode*> plan_node;
    for (const auto& node : plan.nodes) plan_node[node.node_id] = &node;
    const auto edge_shape = [&](const CompiledGraphEdge& edge) -> const std::vector<size_t>* {
        if (const auto layer = layer_at.find(edge.from_node_id); layer != layer_at.end())
            return &config.layers[layer->second].output_shape;
        const auto shapes = config.graph_op_output_shapes.find(edge.from_node_id);
        const auto from = plan_node.find(edge.from_node_id);
        if (shapes == config.graph_op_output_shapes.end() || from == plan_node.end()) return nullptr;
        const auto& pins = from->second->output_pin_ids;
        const auto pin = std::find(pins.begin(), pins.end(), edge.from_pin_id);
        const auto index = static_cast<size_t>(pin - pins.begin());
        return pin == pins.end() || index >= shapes->second.size() ? nullptr : &shapes->second[index];
    };
    std::map<int, bool> carries;  // node id -> what its outputs carry
    for (const auto& node : plan.nodes) {
        bool has_input = false, carried = false;
        const std::vector<size_t>* merged = nullptr;
        if (IsBroadcastingMerge(node.type)) {
            const auto shapes = config.graph_op_output_shapes.find(node.node_id);
            if (shapes != config.graph_op_output_shapes.end() && !shapes->second.empty())
                merged = &shapes->second.front();
        }
        for (const auto& edge : plan.edges) {
            if (edge.to_node_id != node.node_id) continue;
            has_input = true;
            if (merged && !merged->empty() && merged->front() != 1) {
                const std::vector<size_t>* shape = edge_shape(edge);
                if (shape && !shape->empty() && shape->front() == 1) continue;  // broadcast over the steps
            }
            if (start_pin >= 0 && edge.from_pin_id == start_pin) {
                carried = carried || at_input;
                continue;
            }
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
            carries[node.node_id] = has_input ? carried : start_pin < 0 && at_input;
        }
    }
    return reaching;
}

// Whether a sequence reaches each layer: batch-first, or time-first inside
// the Conv1D section (its windows keep the steps, so the lengths pass). A
// source with named parts (TOFIX251 251.13): one walk per part the model
// reads, from that part's pin only. The audio part's features are steps from
// the pin; any other part's only after a layer that starts them, and a layer
// that gives one vector per row (an Embedding of the speaker's one id, [D])
// gives none, so a pool on the speaker's branch pools no steps.
inline std::vector<bool> LayersOnSequenceSteps(const TrainingConfiguration& config) {
    const auto gives = [&](size_t i, bool steps) { return GivesSequenceSteps(config, i, steps); };
    if (!config.HasFields()) return WalkLayerInputs(config, InputIsSequenceSteps(config), gives);
    const auto gives_in_part = [&](size_t i, bool steps) {
        return gives(i, steps) && config.layers[i].output_shape.size() != 1;
    };
    std::vector<bool> on_steps(config.layers.size(), false);
    for (const CompiledFieldPin& field : config.fields) {
        if (field.role != FieldRole::Input || field.pin_id < 0) continue;
        const bool frames = field.name == kSpeechAudioField && InputIsSequenceSteps(config);
        const auto part = WalkLayerInputs(config, frames, gives_in_part, field.pin_id);
        for (size_t i = 0; i < on_steps.size(); ++i) on_steps[i] = on_steps[i] || part[i];
    }
    return on_steps;
}

// Layer `index` is a Global Avg / Max Pool that pools a batch-first sequence
// over its steps (not the pool closing the Conv1D section, which pools its
// time-first [L, C, N]: ClosesSequenceConvSection).
inline bool ClosesSequenceConvSection(const TrainingConfiguration& config, size_t index);

inline bool PoolsSequenceSteps(const TrainingConfiguration& config, size_t index) {
    return index < config.layers.size() && spatial::IsGlobalPoolLayer(config.layers[index].type) &&
           LayersOnSequenceSteps(config)[index] && !ClosesSequenceConvSection(config, index);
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
// can take the lengths): a global pool over a sequence's steps (batch-first),
// or the one closing the Conv1D section (time-first, any statistics).
inline bool BuildsSequencePoolModule(const TrainingConfiguration& config, size_t index) {
    if (index >= config.layers.size() || !spatial::IsGlobalPoolLayer(config.layers[index].type)) return false;
    return PoolsSequenceSteps(config, index) || ClosesSequenceConvSection(config, index);
}

// The model builder makes layer `index` a SequenceBatchNormModule (TOFIX251
// 251.10d): a Batch Norm inside the Conv1D section, each channel of [L, C, N]
// over the rows' real steps.
inline bool BuildsSequenceBatchNorm(const TrainingConfiguration& config, size_t index) {
    if (index >= config.layers.size() || config.layers[index].type != gui::NodeType::BatchNorm) return false;
    try {
        const auto section = ResolveSequenceConvSection(config);
        return section && IsSequenceSectionBatchNorm(*section, index);
    } catch (const std::invalid_argument&) {
        return false;
    }
}

}  // namespace cyxwiz
