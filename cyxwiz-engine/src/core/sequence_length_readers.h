#pragma once

// Which layers read a padded batch's lengths (Engine 2.0 core, TOFIX242 2.5f,
// design "which modules read lengths", Q21): from a token input with a
// padding contract (a Text Tokenizer's table, token sequences), along the
// layers that keep the time axis, LSTM / GRU / RNN read them (2.5f), and so do
// non-causal Multi-Head Attention, Transformer Encoder and non-causal Linear
// Attention (2.5g: padded keys get no attention; a causal attention needs no
// key mask, Q26); the walk stops
// at the first layer that ends or changes the time axis (a recurrent layer
// without return_sequences, Flatten, reshapes, convolutions, pools,
// reductions). Position-wise layers (Embedding, Positional Encoding, Layer
// Norm, Dropout, Dense / Time Distributed, activations, the word + POS
// fusion) and attention blocks keep the axis. In a graph with branches the
// walk follows the graph's edges: an element-wise merge (Add, Multiply,
// Average) or a Concatenate / Split on the feature axis keeps the
// axis of the branches that carry it; any other graph operation ends it
// (TOFIX242 2.5 gap: branched graphs read the lengths too). The model builder
// routes the lengths to these layers' modules, the placement declares their
// route, the PyTorch export packs them.

#include "audio_features.h"
#include "code_export.h"
#include "executable_model.h"
#include "graph_compiler.h"

#include <cyxwiz/sequence_lengths.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

namespace sequence_length_detail {

inline bool BoolParameter(const std::map<std::string, std::string>& parameters, const char* key) {
    const auto it = parameters.find(key);
    return it != parameters.end() && (it->second == "true" || it->second == "1");
}

}  // namespace sequence_length_detail

// A layer of this type is built as a module that can take the lengths (one
// SequenceLengthReader module per such layer, in layer order).
inline bool TakesSequenceLengths(gui::NodeType type) {
    return type == gui::NodeType::LSTM || type == gui::NodeType::GRU || type == gui::NodeType::RNN ||
           type == gui::NodeType::MultiHeadAttention || type == gui::NodeType::TransformerEncoder ||
           type == gui::NodeType::LinearAttention;
}

inline bool ReadsSequenceLengths(gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    if (type == gui::NodeType::MultiHeadAttention || type == gui::NodeType::LinearAttention)
        return !sequence_length_detail::BoolParameter(parameters, "causal");
    return TakesSequenceLengths(type);
}

inline bool KeepsSequenceAxis(gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    switch (type) {
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN:
            return sequence_length_detail::BoolParameter(parameters, "return_sequences");
        case gui::NodeType::Concatenate:
            // The word + POS fusion joins the two embeddings per token
            return sequence_length_detail::BoolParameter(parameters, "sequence_feature_fusion");
        case gui::NodeType::Embedding:
        case gui::NodeType::PositionalEncoding:
        case gui::NodeType::LayerNorm:
        case gui::NodeType::Dropout:
        case gui::NodeType::Dense:
        case gui::NodeType::TimeDistributed:
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::ReLU:
        case gui::NodeType::LeakyReLU:
        case gui::NodeType::PReLU:
        case gui::NodeType::ELU:
        case gui::NodeType::SELU:
        case gui::NodeType::GELU:
        case gui::NodeType::Swish:
        case gui::NodeType::Mish:
        case gui::NodeType::Sigmoid:
        case gui::NodeType::Tanh:
        case gui::NodeType::Softmax:
        case gui::NodeType::Identity:
            return true;
        default:
            return false;
    }
}

// Padded token rows, or whole audio clips (TOFIX251 251.7): a batch of whole
// clips is as long as its longest, and each clip's own frames come with it.
// With a length cap every clip has the cap's frames, a shorter recording
// padded with silence as the Data Input says, and the layers read them all
// (the batch still carries the clips' own frames, for the statistics).
inline bool RunHasSequenceLengths(const TrainingConfiguration& config) {
    return config.token_padding.has_value() || config.sequence_batch.enabled ||
           (ReadsFrameSequences(config) && config.audio_preprocessing.clip_mode == AudioClipMode::Whole);
}

namespace sequence_length_detail {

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

}  // namespace sequence_length_detail

inline std::vector<bool> LayersReadingSequenceLengths(const TrainingConfiguration& config) {
    std::vector<bool> reads(config.layers.size(), false);
    if (!RunHasSequenceLengths(config)) return reads;
    if (config.graph_op_node_ids.empty() && config.multi_input_layer_node_ids.empty()) {
        for (size_t i = 0; i < config.layers.size(); ++i) {
            const auto& layer = config.layers[i];
            reads[i] = ReadsSequenceLengths(layer.type, layer.parameters);
            if (!KeepsSequenceAxis(layer.type, layer.parameters)) break;
        }
        return reads;
    }
    // A graph with branches: along its edges, in the plan's run order. A node
    // that is neither a layer nor a graph operation (the data path) passes the
    // padded rows on.
    const auto& plan = config.graph_plan;
    if (!plan.available) return reads;
    std::map<int, size_t> layer_at;
    for (size_t i = 0; i < config.layers.size(); ++i) layer_at[config.layers[i].node_id] = i;
    const auto is_graph_op = [&](int node_id) {
        return std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(), node_id) !=
               config.graph_op_node_ids.end();
    };
    std::map<int, bool> carries;  // node id -> its outputs hold the padded time axis
    for (const auto& node : plan.nodes) {
        bool has_input = false, padded_input = false;
        for (const auto& edge : plan.edges) {
            if (edge.to_node_id != node.node_id) continue;
            has_input = true;
            const auto from = carries.find(edge.from_node_id);
            padded_input = padded_input || (from != carries.end() && from->second);
        }
        const auto layer = layer_at.find(node.node_id);
        if (layer != layer_at.end()) {
            const auto& compiled = config.layers[layer->second];
            reads[layer->second] = padded_input && ReadsSequenceLengths(compiled.type, compiled.parameters);
            carries[node.node_id] = padded_input && KeepsSequenceAxis(compiled.type, compiled.parameters);
        } else if (is_graph_op(node.node_id)) {
            carries[node.node_id] = padded_input && sequence_length_detail::GraphOperationKeepsSequenceAxis(node);
        } else {
            carries[node.node_id] = !has_input || padded_input;
        }
    }
    return reads;
}

// One flag per layer whose module can take lengths (TakesSequenceLengths), in
// layer order: whether it reads them. The builder makes one
// SequenceLengthReader module per such layer, in the same order, so the
// k-th flag belongs to the model's k-th reader module (a saved model keeps
// the flags: ModelManifest::sequence_length_readers).
inline std::vector<bool> SequenceLengthReaderFlags(const TrainingConfiguration& config) {
    const auto reads = LayersReadingSequenceLengths(config);
    std::vector<bool> flags;
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (TakesSequenceLengths(config.layers[i].type)) flags.push_back(reads[i]);
    return flags;
}

// The pad id the run's lengths are read from when a layer reads them: the
// Text Tokenizer's pad value, or the token sequences' word pad id. Audio
// frames have none: their lengths come only with the batch, and a forward
// without them reads every frame.
inline std::optional<int64_t> SequenceLengthsPadId(const TrainingConfiguration& config) {
    if (!config.token_padding && !config.sequence_batch.enabled) return std::nullopt;
    const auto reads = LayersReadingSequenceLengths(config);
    if (std::find(reads.begin(), reads.end(), true) == reads.end()) return std::nullopt;
    return config.token_padding ? config.token_padding->pad_id : config.sequence_batch.word_pad_id;
}

// The module indices `flags` route to among `module_count` modules
// (`module_at(m)`): the k-th SequenceLengthReader module reads when the k-th
// flag says so. None when the two do not pair up (a model built otherwise),
// with a warning naming `who`.
template <class ModuleAt>
std::vector<size_t> LengthReaderModules(const std::vector<bool>& flags, size_t module_count, ModuleAt module_at,
                                        const char* who) {
    std::vector<size_t> reader_modules;
    for (size_t m = 0; m < module_count; ++m)
        if (dynamic_cast<SequenceLengthReader*>(module_at(m))) reader_modules.push_back(m);
    std::vector<size_t> routed;
    if (reader_modules.size() == flags.size()) {
        for (size_t k = 0; k < reader_modules.size(); ++k)
            if (flags[k]) routed.push_back(reader_modules[k]);
    } else if (std::find(flags.begin(), flags.end(), true) != flags.end()) {
        spdlog::warn("{}: {} layers read sequence lengths but the model has {} modules that take them; "
                     "the padded rows are read whole",
                     who, flags.size(), reader_modules.size());
    }
    return routed;
}

// Routes the run's lengths to the modules of the layers that read them
// (IExecutableModel::RouteSequenceLengths), and the pad id a forward without
// a batch's lengths reads them with (IExecutableModel::SetTokenPadId).
inline void RouteSequenceLengths(IExecutableModel& model, const TrainingConfiguration& config) {
    auto routed = LengthReaderModules(SequenceLengthReaderFlags(config), model.LayerCount(),
                                      [&model](size_t m) { return model.LayerModule(m); }, "ModelBuilder");
    model.SetTokenPadId(routed.empty() ? std::nullopt : SequenceLengthsPadId(config));
    model.RouteSequenceLengths(std::move(routed));
}

// The export of a compiled run packs the rows for the layers that read the
// lengths (CodeExportOptions::token_pad_id / packed_layer_nodes): the Text
// Tokenizer's pad id, or the token sequences' word pad id.
inline void AddSequenceLengthsToExport(const TrainingConfiguration& config, CodeExportOptions& options) {
    const auto reads = LayersReadingSequenceLengths(config);
    options.packed_layer_nodes.clear();
    for (size_t i = 0; i < reads.size(); ++i)
        if (reads[i]) options.packed_layer_nodes.push_back(config.layers[i].node_id);
    options.token_pad_id = SequenceLengthsPadId(config);
}

}  // namespace cyxwiz
