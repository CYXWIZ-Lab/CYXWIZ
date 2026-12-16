#pragma once

// Which layers read a padded batch's lengths (Engine 2.0 core, TOFIX242 2.5f,
// design "which modules read lengths", Q21): from a token input with a
// padding contract (a Text Tokenizer's table, token sequences), along the
// layers that keep the time axis, LSTM / GRU / RNN read them (2.5f), and so do
// non-causal Multi-Head Attention, Transformer Encoder and non-causal Linear
// Attention (2.5g: padded keys get no attention; a causal attention needs no
// key mask, Q26), and a Global Avg / Max Pool that pools the steps (251.10a:
// each row over its own steps, sequence_pool_layers.h), and Conv1D and Max /
// Avg Pool 1D with the global pool closing their section (251.10b: each reads
// its rows' own steps after the windows before it), and a Batch Norm inside
// that section (251.10d: each channel over the rows' real steps); the walk stops at the
// first layer that ends or changes the time axis otherwise (a recurrent layer
// without return_sequences, Flatten, reshapes, 2-D convolutions and pools,
// reductions, Dense). Position-wise layers (Embedding, Positional Encoding,
// Layer Norm, Dropout, Time Distributed, activations, Softmax, the word + POS
// fusion) and the attention blocks that read the lengths or are causal keep
// the axis; Cross Attention keeps the steps but mixes its unmasked keys'
// padding into them, so the lengths stop there (SequenceStepRuleAt in
// sequence_pool_layers.h is the one table). In a graph with branches the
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
#include "sequence_pool_layers.h"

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

// Layer `index` is built as a module that can take the lengths (one
// SequenceLengthReader module per such layer, in layer order): the recurrent
// and attention layers, Conv1D and the 1-D pools, a Batch Norm inside their
// section (SequenceBatchNormModule), and the global pools built as
// SequencePoolModule.
inline bool TakesSequenceLengths(const TrainingConfiguration& config, size_t index) {
    const gui::NodeType type = config.layers[index].type;
    return type == gui::NodeType::LSTM || type == gui::NodeType::GRU || type == gui::NodeType::RNN ||
           type == gui::NodeType::MultiHeadAttention || type == gui::NodeType::TransformerEncoder ||
           type == gui::NodeType::LinearAttention || spatial::IsSequenceWindowLayer(type) ||
           BuildsSequenceBatchNorm(config, index) || BuildsSequencePoolModule(config, index);
}

// Layer `index` reads the lengths when the padded steps reach it: a
// non-causal attention, a recurrent layer, Conv1D and the 1-D pools, a global
// pool over the steps or closing the Conv1D section.
inline bool ReadsSequenceLengths(const TrainingConfiguration& config, size_t index) {
    const auto& layer = config.layers[index];
    if (layer.type == gui::NodeType::MultiHeadAttention || layer.type == gui::NodeType::LinearAttention)
        return !sequence_length_detail::BoolParameter(layer.parameters, "causal");
    if (spatial::IsGlobalPoolLayer(layer.type)) return BuildsSequencePoolModule(config, index);
    return TakesSequenceLengths(config, index);
}

// The padded rows' lengths pass layer `index`: it keeps (or gives) the steps
// and keeps the padded steps out of the real ones (SequenceStepRuleAt).
inline bool KeepsSequenceAxis(const TrainingConfiguration& config, size_t index) {
    const SequenceStepRule rule = SequenceStepRuleAt(config, index);
    return (rule.starts || rule.keeps) && rule.rows_apart;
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

inline std::vector<bool> LayersReadingSequenceLengths(const TrainingConfiguration& config) {
    std::vector<bool> reads(config.layers.size(), false);
    if (!RunHasSequenceLengths(config)) return reads;
    // The padded rows reach the model's input; along the edges of a graph
    // with branches, in the plan's run order (WalkLayerInputs).
    const auto padded = WalkLayerInputs(config, true, [&](size_t i, bool reaching) {
        return reaching && KeepsSequenceAxis(config, i);
    });
    for (size_t i = 0; i < config.layers.size(); ++i) reads[i] = padded[i] && ReadsSequenceLengths(config, i);
    return reads;
}

// A Global Avg / Max Pool over a sequence's steps, in a run whose batches
// carry each row's length, that the lengths do not reach: the layer where they
// stopped (the nearest one before it that they reached and could not pass),
// or the pool itself when none did. Empty when the pool reads them, or the run
// has none, or the pool does not pool steps. The compiler warns with it.
inline std::optional<size_t> SequencePoolLengthsStop(const TrainingConfiguration& config, size_t index) {
    if (!RunHasSequenceLengths(config) || !PoolsSequenceSteps(config, index)) return std::nullopt;
    const auto padded = WalkLayerInputs(config, true, [&](size_t i, bool reaching) {
        return reaching && KeepsSequenceAxis(config, i);
    });
    if (padded[index]) return std::nullopt;
    for (size_t j = index; j-- > 0;)
        if (padded[j] && !KeepsSequenceAxis(config, j)) return j;
    return index;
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
        if (TakesSequenceLengths(config, i)) flags.push_back(reads[i]);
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

// The indices of the SequenceLengthReader modules among `module_count`
// modules (`module_at(m)`), in module order.
template <class ModuleAt>
std::vector<size_t> SequenceLengthReaderModules(size_t module_count, ModuleAt module_at) {
    std::vector<size_t> reader_modules;
    for (size_t m = 0; m < module_count; ++m)
        if (dynamic_cast<SequenceLengthReader*>(module_at(m))) reader_modules.push_back(m);
    return reader_modules;
}

// The module indices `flags` route to among `module_count` modules
// (`module_at(m)`): the k-th SequenceLengthReader module reads when the k-th
// flag says so. None when the two do not pair up (a model built otherwise),
// with a warning naming `who`.
template <class ModuleAt>
std::vector<size_t> LengthReaderModules(const std::vector<bool>& flags, size_t module_count, ModuleAt module_at,
                                        const char* who) {
    const std::vector<size_t> reader_modules = SequenceLengthReaderModules(module_count, module_at);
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
// Tokenizer's pad id, or the token sequences' word pad id. Whole audio clips
// carry their lengths with the batch: the forward takes them
// (CodeExportOptions::lengths_argument).
inline void AddSequenceLengthsToExport(const TrainingConfiguration& config, CodeExportOptions& options) {
    const auto reads = LayersReadingSequenceLengths(config);
    options.packed_layer_nodes.clear();
    for (size_t i = 0; i < reads.size(); ++i)
        if (reads[i]) options.packed_layer_nodes.push_back(config.layers[i].node_id);
    options.token_pad_id = SequenceLengthsPadId(config);
    options.lengths_argument = !options.token_pad_id && !options.packed_layer_nodes.empty();
}

}  // namespace cyxwiz
