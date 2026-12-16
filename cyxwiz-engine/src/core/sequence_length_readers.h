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
//
// A source with named parts (a paired speech Data Input, TOFIX251 251.13)
// gives each padded part its own lengths: the walk runs once per padded part
// bound as an input, from that part's pin only, and each layer reads the
// lengths of the part that reaches it. A part without padding (the speaker)
// starts no walk. A layer that reads lengths and that two parts reach is
// refused at Compile (SequenceLengthsClashes): a layer masks by one.

#include "audio_features.h"
#include "code_export.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "loss_node_types.h"
#include "paired_speech_text.h"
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

// A part of a source with named parts whose rows are padded at the end and
// that feeds the model (TOFIX251 251.13): its lengths start a walk.
inline bool IsPaddedInputField(const CompiledFieldPin& field) {
    return field.role == FieldRole::Input && field.lengths_padded && field.pin_id >= 0;
}

// Padded token rows, or whole audio clips (TOFIX251 251.7): a batch of whole
// clips is as long as its longest, and each clip's own frames come with it.
// With a length cap every clip has the cap's frames, a shorter recording
// padded with silence as the Data Input says, and the layers read them all
// (the batch still carries the clips' own frames, for the statistics). A
// source with named parts: a padded part bound as an input (each part
// carries its own lengths; the speaker none).
inline bool RunHasSequenceLengths(const TrainingConfiguration& config) {
    if (config.HasFields())
        return std::any_of(config.fields.begin(), config.fields.end(), IsPaddedInputField);
    return config.token_padding.has_value() || config.sequence_batch.enabled ||
           (ReadsFrameSequences(config) && config.audio_preprocessing.clip_mode == AudioClipMode::Whole);
}

// Whether one input's padded rows reach each layer: along the layers that
// keep them apart, and the edges of a graph with branches in the plan's run
// order (WalkLayerInputs). `start_pin` -1: the model's one input; otherwise
// a part's pin (TOFIX251 251.13).
inline std::vector<bool> PaddedRowsReaching(const TrainingConfiguration& config, int start_pin = -1) {
    return WalkLayerInputs(
        config, true, [&](size_t i, bool reaching) { return reaching && KeepsSequenceAxis(config, i); }, start_pin);
}

// Per layer, the padded input parts whose rows reach it (their indices in
// config.fields, in pin order): one walk per part (TOFIX251 251.13). Every
// list is empty for a run without named parts.
inline std::vector<std::vector<size_t>> FieldsReachingLayers(const TrainingConfiguration& config) {
    std::vector<std::vector<size_t>> reaching(config.layers.size());
    for (size_t f = 0; f < config.fields.size(); ++f) {
        if (!IsPaddedInputField(config.fields[f])) continue;
        const auto padded = PaddedRowsReaching(config, config.fields[f].pin_id);
        for (size_t i = 0; i < padded.size(); ++i)
            if (padded[i]) reaching[i].push_back(f);
    }
    return reaching;
}

inline std::vector<bool> LayersReadingSequenceLengths(const TrainingConfiguration& config) {
    std::vector<bool> reads(config.layers.size(), false);
    if (!RunHasSequenceLengths(config)) return reads;
    if (config.HasFields()) {
        const auto reaching = FieldsReachingLayers(config);
        for (size_t i = 0; i < config.layers.size(); ++i)
            reads[i] = !reaching[i].empty() && ReadsSequenceLengths(config, i);
        return reads;
    }
    // The padded rows reach the model's input.
    const auto padded = PaddedRowsReaching(config);
    for (size_t i = 0; i < config.layers.size(); ++i) reads[i] = padded[i] && ReadsSequenceLengths(config, i);
    return reads;
}

// The input whose lengths each layer reads, per layer (TOFIX251 251.13): 0
// for the one input of a run, a part's index in config.fields for a source
// with named parts; empty where the layer reads none. A layer two parts
// reach is given the first's (Compile refuses it: SequenceLengthsClashes).
inline std::vector<std::optional<size_t>> LayersSequenceLengthsInput(const TrainingConfiguration& config) {
    std::vector<std::optional<size_t>> input(config.layers.size());
    if (!config.HasFields()) {
        const auto reads = LayersReadingSequenceLengths(config);
        for (size_t i = 0; i < config.layers.size(); ++i)
            if (reads[i]) input[i] = 0;
        return input;
    }
    if (!RunHasSequenceLengths(config)) return input;
    const auto reaching = FieldsReachingLayers(config);
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (!reaching[i].empty() && ReadsSequenceLengths(config, i)) input[i] = reaching[i].front();
    return input;
}

// A layer that reads lengths and that the padded rows of two parts reach
// (TOFIX251 251.13): it masks by one part's lengths, so Compile refuses it,
// naming the layer (its index) and the first two parts (their indices in
// config.fields).
struct SequenceLengthsClash {
    size_t layer = 0;
    size_t first = 0;
    size_t second = 0;
};

inline std::vector<SequenceLengthsClash> SequenceLengthsClashes(const TrainingConfiguration& config) {
    std::vector<SequenceLengthsClash> clashes;
    if (!config.HasFields() || !RunHasSequenceLengths(config)) return clashes;
    const auto reaching = FieldsReachingLayers(config);
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (reaching[i].size() >= 2 && ReadsSequenceLengths(config, i))
            clashes.push_back({i, reaching[i][0], reaching[i][1]});
    return clashes;
}

// A Global Avg / Max Pool over a sequence's steps, in a run whose batches
// carry each row's length, that the lengths do not reach: the layer where they
// stopped (the nearest one before it that they reached and could not pass),
// or the pool itself when none did. Empty when the pool reads them, or the run
// has none, or the pool does not pool steps. The compiler warns with it. A
// source with named parts: the lengths of any padded input part.
inline std::optional<size_t> SequencePoolLengthsStop(const TrainingConfiguration& config, size_t index) {
    if (!RunHasSequenceLengths(config) || !PoolsSequenceSteps(config, index)) return std::nullopt;
    std::vector<bool> padded;
    if (config.HasFields()) {
        const auto reaching = FieldsReachingLayers(config);
        for (const auto& fields : reaching) padded.push_back(!fields.empty());
    } else {
        padded = PaddedRowsReaching(config);
    }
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

// The input each of those modules reads, in the same order
// (LayersSequenceLengthsInput): empty where it reads none (TOFIX251 251.13).
inline std::vector<std::optional<size_t>> SequenceLengthReaderInputs(const TrainingConfiguration& config) {
    const auto input = LayersSequenceLengthsInput(config);
    std::vector<std::optional<size_t>> inputs;
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (TakesSequenceLengths(config, i)) inputs.push_back(input[i]);
    return inputs;
}

// The pad id the run's lengths are read from when a layer reads them: the
// Text Tokenizer's pad value, or the token sequences' word pad id. Audio
// frames have none: their lengths come only with the batch, and a forward
// without them reads every frame. Nor has a source with named parts: each
// part's lengths come with the batch (TOFIX251 251.13).
inline std::optional<int64_t> SequenceLengthsPadId(const TrainingConfiguration& config) {
    if (config.HasFields() || (!config.token_padding && !config.sequence_batch.enabled)) return std::nullopt;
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

// The routes `inputs` (one per reader layer, SequenceLengthReaderInputs) give
// among `module_count` modules (`module_at(m)`): the k-th
// SequenceLengthReader module reads the k-th entry's input when it has one.
// None when the two do not pair up (a model built otherwise), with a warning
// naming `who`.
template <class ModuleAt>
std::vector<SequenceLengthsRoute> LengthReaderModules(const std::vector<std::optional<size_t>>& inputs,
                                                      size_t module_count, ModuleAt module_at, const char* who) {
    const std::vector<size_t> reader_modules = SequenceLengthReaderModules(module_count, module_at);
    std::vector<SequenceLengthsRoute> routed;
    const auto reads = [](const std::optional<size_t>& input) { return input.has_value(); };
    if (reader_modules.size() == inputs.size()) {
        for (size_t k = 0; k < reader_modules.size(); ++k)
            if (inputs[k]) routed.push_back({reader_modules[k], *inputs[k]});
    } else if (std::any_of(inputs.begin(), inputs.end(), reads)) {
        spdlog::warn("{}: {} layers read sequence lengths but the model has {} modules that take them; "
                     "the padded rows are read whole",
                     who, inputs.size(), reader_modules.size());
    }
    return routed;
}

// Routes the run's lengths to the modules of the layers that read them, each
// with the input its lengths come from (IExecutableModel::RouteSequenceLengths),
// and the pad id a forward without a batch's lengths reads them with
// (IExecutableModel::SetTokenPadId).
inline void RouteSequenceLengths(IExecutableModel& model, const TrainingConfiguration& config) {
    auto routed = LengthReaderModules(SequenceLengthReaderInputs(config), model.LayerCount(),
                                      [&model](size_t m) { return model.LayerModule(m); }, "ModelBuilder");
    model.SetTokenPadId(routed.empty() ? std::nullopt : SequenceLengthsPadId(config));
    model.RouteSequenceLengths(std::move(routed));
}

// The export of a compiled run packs the rows for the layers that read the
// lengths (CodeExportOptions::token_pad_id / packed_layer_nodes): the Text
// Tokenizer's pad id, or the token sequences' word pad id. Whole audio clips
// carry their lengths with the batch: the forward takes them
// (CodeExportOptions::lengths_argument). A source with named parts (TOFIX251
// 251.13): each part bound as an input is one argument, with the layers that
// read its own lengths (LayersSequenceLengthsInput); the text's are counted
// from its pad id, every other part's are given beside it. A padded part as
// the target of a loss that reads each row's length (TOFIX251 251.14) is
// named in padded_targets, for every loss of the run (251.15).
inline void AddSequenceLengthsToExport(const TrainingConfiguration& config, CodeExportOptions& options) {
    options.packed_layer_nodes.clear();
    options.named_inputs.clear();
    options.padded_targets.clear();
    if (config.HasFields()) {
        options.token_pad_id.reset();
        options.lengths_argument = false;
        for (const CompiledLoss& loss : RunLosses(config))
            if (loss.target_padded && LossReadsTargetLengths(loss.type) &&
                std::find(options.padded_targets.begin(), options.padded_targets.end(), loss.target_part) ==
                    options.padded_targets.end())
                options.padded_targets.push_back(loss.target_part);
        const auto input = LayersSequenceLengthsInput(config);
        for (size_t f = 0; f < config.fields.size(); ++f) {
            const CompiledFieldPin& field = config.fields[f];
            if (field.role != FieldRole::Input || field.pin_id < 0) continue;
            ExportNamedInput named;
            named.name = field.name;
            named.pin_id = field.pin_id;
            for (size_t i = 0; i < input.size(); ++i)
                if (input[i] == f) named.packed_layer_nodes.push_back(config.layers[i].node_id);
            if (field.name == kSpeechTextField) named.pad_id = kSpeechTextPadId;
            options.named_inputs.push_back(std::move(named));
        }
        return;
    }
    const auto reads = LayersReadingSequenceLengths(config);
    for (size_t i = 0; i < reads.size(); ++i)
        if (reads[i]) options.packed_layer_nodes.push_back(config.layers[i].node_id);
    options.token_pad_id = SequenceLengthsPadId(config);
    options.lengths_argument = !options.token_pad_id && !options.packed_layer_nodes.empty();
}

}  // namespace cyxwiz
