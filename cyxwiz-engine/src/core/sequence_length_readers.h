#pragma once

// Which layers read a padded batch's lengths (Engine 2.0 core, TOFIX242 2.5f,
// design "which modules read lengths", Q21): from a token input with a
// padding contract (a Text Tokenizer's table, token sequences), along the
// layers that keep the time axis, LSTM / GRU / RNN read them (2.5f), and so do
// non-causal Multi-Head Attention, Transformer Encoder and non-causal Linear
// Attention (2.5g: padded keys get no attention; a causal attention needs no
// key mask, Q26), and a Global Avg / Max Pool that pools the steps (251.10a:
// each row over its own steps, sequence_pool_layers.h) or an Attentive Pool or a
// Squeeze-Excitation on the steps (251.21e), and Conv1D and Max /
// Avg Pool 1D with the global pool closing their section (251.10b: each reads
// its rows' own steps after the windows before it), a Batch Norm inside
// that section (251.10d: each channel over the rows' real steps), and in a
// graph with branches a Batch Norm or a Flatten on a Conv1D's steps (251.20a);
// the walk stops at the first layer that ends or changes the time axis otherwise (a recurrent layer
// without return_sequences, Flatten, reshapes, 2-D convolutions and pools,
// reductions, Dense). Position-wise layers (Embedding, Positional Encoding,
// Layer Norm, Dropout, Time Distributed, activations, Softmax, the word + POS
// fusion) and the attention blocks that read the lengths or are causal keep
// the axis. Cross Attention masks its Key and Value steps and hands on
// Query's lengths (SequenceStepRuleAt in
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
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "sequence_pool_layers.h"

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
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
// and attention layers, Conv1D and the 1-D pools, a Batch Norm on their steps
// (SequenceBatchNormModule), a Flatten on sequence paths
// (SequenceStepsFlattenModule), a Squeeze-Excitation on steps
// (SequenceSqueezeExcitationModule), the Attentive Pool, and the global pools
// built as SequencePoolModule.
inline bool TakesSequenceLengths(const TrainingConfiguration& config, size_t index) {
    const gui::NodeType type = config.layers[index].type;
    return type == gui::NodeType::LSTM || type == gui::NodeType::GRU || type == gui::NodeType::RNN ||
           type == gui::NodeType::MultiHeadAttention || type == gui::NodeType::TransformerEncoder ||
           type == gui::NodeType::LinearAttention || spatial::IsSequenceWindowLayer(type) ||
           BuildsSequenceBatchNorm(config, index) || BuildsSequenceStepsFlatten(config, index) ||
           spatial::SqueezesSequenceSteps(type, config.layers[index].input_shape) ||
           EndsStepsByPooling(config, index);
}

// Layer `index` reads the lengths when the padded steps reach it: a
// non-causal attention, a recurrent layer, Conv1D and the 1-D pools, a
// Squeeze-Excitation on steps, a global pool over the steps or closing the
// Conv1D section, an Attentive Pool.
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
inline std::vector<bool> PaddedRowsReaching(const TrainingConfiguration& config, int start_pin = -1,
                                            size_t attention_pin = 0) {
    return WalkLayerInputs(
        config, true, [&](size_t i, bool reaching) { return reaching && KeepsSequenceAxis(config, i); }, start_pin,
        attention_pin);
}

// Per layer, the padded input parts whose rows reach it (their indices in
// config.fields, in pin order): one walk per part (TOFIX251 251.13). Every
// list is empty for a run without named parts.
inline std::vector<std::vector<size_t>> FieldsReachingLayers(const TrainingConfiguration& config,
                                                            size_t attention_pin = 0) {
    std::vector<std::vector<size_t>> reaching(config.layers.size());
    for (size_t f = 0; f < config.fields.size(); ++f) {
        if (!IsPaddedInputField(config.fields[f])) continue;
        auto padded = PaddedRowsReaching(config, config.fields[f].pin_id, attention_pin);
        // A Duration Average (TOFIX251 251.20b) gives one value per character
        // again: the text's rows go on from its output pin. So do the sound's
        // from an Apply Mask's (251.21d), which gives the same samples.
        const bool sound = config.fields[f].name == kSoundPart;
        if (sound || &config.fields[f] == config.FieldOfType(kTextType))
            for (const CompiledGraphNode& node : config.graph_plan.nodes) {
                const auto maker = sound ? gui::NodeType::ApplyMask : gui::NodeType::DurationAverage;
                if (node.type != maker || node.output_pin_ids.empty()) continue;
                const auto after = PaddedRowsReaching(config, node.output_pin_ids.front(), attention_pin);
                for (size_t i = 0; i < padded.size(); ++i) padded[i] = padded[i] || after[i];
            }
        for (size_t i = 0; i < padded.size(); ++i)
            if (padded[i]) reaching[i].push_back(f);
    }
    return reaching;
}

// Lengths a layer makes (TOFIX251 251.16, design tofix251_s16 section 6):
// a Length Regulator gives its frames' lengths (each row's sum of its
// durations), so its output pin starts a walk of its own, as a part's pin
// does. Each such domain counts as its frames part (CompiledLayer::frames_part:
// in training its lengths are that part's) and names the layer that makes it.
struct SequenceLengthsDomain {
    size_t field = 0;                // its index in config.fields
    std::optional<size_t> made_by;   // the layer that makes its lengths; none: the part's own
};

// Layer `index` makes its output's lengths (a SequenceLengthsMaker module)
// and reads its inputs' by slot (a SequenceLengthsBySlotReader): a Length
// Regulator with its frames part found.
inline bool MakesSequenceLengths(const TrainingConfiguration& config, size_t index) {
    return config.layers[index].type == gui::NodeType::LengthRegulator && !config.layers[index].frames_part.empty();
}

inline std::optional<size_t> FieldIndex(const TrainingConfiguration& config, const CompiledFieldPin* field) {
    if (!field) return std::nullopt;
    return static_cast<size_t>(field - config.fields.data());
}
inline std::optional<size_t> FieldIndex(const TrainingConfiguration& config, const std::string& name) {
    for (size_t f = 0; f < config.fields.size(); ++f)
        if (config.fields[f].name == name) return f;
    return std::nullopt;
}

// Per layer, the domains whose rows reach it: the padded input parts'
// (FieldsReachingLayers, in pin order), then the made ones in layer order.
// A graph without a layer that makes lengths: exactly the parts'.
inline std::vector<std::vector<SequenceLengthsDomain>> DomainsReachingLayers(const TrainingConfiguration& config,
                                                                            size_t attention_pin = 0) {
    std::vector<std::vector<SequenceLengthsDomain>> reaching(config.layers.size());
    const auto fields = FieldsReachingLayers(config, attention_pin);
    for (size_t i = 0; i < fields.size(); ++i)
        for (size_t f : fields[i]) reaching[i].push_back({f, std::nullopt});
    if (!config.RunsOnGraphRuntime() || !config.graph_plan.available) return reaching;
    for (size_t m = 0; m < config.layers.size(); ++m) {
        if (!MakesSequenceLengths(config, m)) continue;
        const auto frames = FieldIndex(config, config.layers[m].frames_part);
        const auto node = std::find_if(config.graph_plan.nodes.begin(), config.graph_plan.nodes.end(),
                                       [&](const CompiledGraphNode& n) { return n.node_id == config.layers[m].node_id; });
        if (!frames || node == config.graph_plan.nodes.end() || node->output_pin_ids.empty()) continue;
        const auto made = PaddedRowsReaching(config, node->output_pin_ids.front(), attention_pin);
        for (size_t i = 0; i < made.size(); ++i)
            if (made[i]) reaching[i].push_back({*frames, m});
    }
    return reaching;
}

// The two memory pins can come from different input parts or from a
// shared branch. A single mask is valid only when both have lengths from
// one unambiguous source per pin. The module checks the actual row counts.
struct CrossAttentionLengths {
    size_t layer;
    SequenceLengthsDomain key, value;
    std::string refusal;
};

inline std::vector<CrossAttentionLengths> CrossAttentionLengthInputs(const TrainingConfiguration& config) {
    std::vector<CrossAttentionLengths> inputs;
    if (!RunHasSequenceLengths(config) || !config.RunsOnGraphRuntime() ||
        std::none_of(config.layers.begin(), config.layers.end(),
                     [](const CompiledLayer& l) { return l.type == gui::NodeType::CrossAttention; })) return inputs;
    const auto domains = [&](size_t pin) {
        if (config.HasFields()) return DomainsReachingLayers(config, pin);
        std::vector<std::vector<SequenceLengthsDomain>> result(config.layers.size());
        const auto reaching = PaddedRowsReaching(config, -1, pin);
        for (size_t i = 0; i < reaching.size(); ++i)
            if (reaching[i]) result[i].push_back({0, std::nullopt});
        return result;
    };
    const auto keys = domains(1);
    const auto values = domains(2);
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (config.layers[i].type != gui::NodeType::CrossAttention || (keys[i].empty() && values[i].empty())) continue;
        if (keys[i].size() != 1 || values[i].size() != 1) {
            inputs.push_back({i, {}, {}, "Cross Attention needs one source of lengths each for Key and Value "
                                         "when either is padded"});
        } else {
            inputs.push_back({i, keys[i].front(), values[i].front(), {}});
        }
    }
    return inputs;
}

inline std::vector<bool> LayersReadingSequenceLengths(const TrainingConfiguration& config) {
    std::vector<bool> reads(config.layers.size(), false);
    if (!RunHasSequenceLengths(config)) return reads;
    if (config.HasFields()) {
        const auto reaching = DomainsReachingLayers(config);
        for (size_t i = 0; i < config.layers.size(); ++i)
            reads[i] = !reaching[i].empty() && ReadsSequenceLengths(config, i);
    } else {
        const auto padded = PaddedRowsReaching(config);
        for (size_t i = 0; i < config.layers.size(); ++i) reads[i] = padded[i] && ReadsSequenceLengths(config, i);
    }
    for (const auto& cross : CrossAttentionLengthInputs(config)) reads[cross.layer] = cross.refusal.empty();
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

// The layer whose made lengths each layer reads (TOFIX251 251.16): a reading
// layer that only a made domain reaches (after a Length Regulator); empty
// for every other layer, and for every layer of a graph without one.
inline std::vector<std::optional<size_t>> LayersMadeSequenceLengthsBy(const TrainingConfiguration& config) {
    std::vector<std::optional<size_t>> made_by(config.layers.size());
    if (!config.HasFields() || !RunHasSequenceLengths(config)) return made_by;
    const auto reaching = DomainsReachingLayers(config);
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (!reaching[i].empty() && reaching[i].front().made_by && ReadsSequenceLengths(config, i))
            made_by[i] = reaching[i].front().made_by;
    return made_by;
}

// A part a route reads lengths of, so a step gives them (ForwardStep): a
// padded input part, or the frames part of a layer that makes lengths (the
// Length Regulator's frame count; it may be a loss's target only).
inline bool IsLengthsField(const TrainingConfiguration& config, size_t f) {
    const CompiledFieldPin& field = config.fields[f];
    if (IsPaddedInputField(field)) return true;
    if (!field.lengths_padded) return false;
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (MakesSequenceLengths(config, i) && config.layers[i].frames_part == field.name) return true;
    return false;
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
    // A made domain counts as its frames part (TOFIX251 251.16): the text's
    // and the frames' rows meeting in one reader are two lengths.
    const auto reaching = DomainsReachingLayers(config);
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (reaching[i].size() < 2 || !ReadsSequenceLengths(config, i)) continue;
        const auto other = std::find_if(reaching[i].begin() + 1, reaching[i].end(), [&](const SequenceLengthsDomain& d) {
            return d.field != reaching[i].front().field;
        });
        if (other != reaching[i].end()) clashes.push_back({i, reaching[i].front().field, other->field});
    }
    return clashes;
}

// The steps of a path began at a part whose rows all have one length: there
// is no padding among them, though another part of the batch has some.
inline bool StepsHaveOneLength(const TrainingConfiguration& config, const SequencePath& path) {
    return std::any_of(config.fields.begin(), config.fields.end(), [&](const CompiledFieldPin& field) {
        return path.origin == field.pin_id && field.role == FieldRole::Input && !field.lengths_padded;
    });
}

// A Global Avg / Max Pool or an Attentive Pool over a sequence's steps, or the first Conv1D or 1-D
// pool on another layer's steps, in a run whose batches carry each row's
// length, that the lengths do not reach: the layer where they stopped (the
// nearest one before it that they reached and could not pass), or the layer
// itself when none did. Empty when the layer reads them, or the run has none,
// or the layer reads no such steps. The compiler warns with it. A source with
// named parts: the lengths of any padded input part.
inline std::optional<size_t> SequenceLengthsStop(const TrainingConfiguration& config, size_t index) {
    if (!RunHasSequenceLengths(config)) return std::nullopt;
    if (spatial::IsSequenceWindowLayer(config.layers[index].type)) {
        const SequencePath path = ResolveSequencePaths(config).inputs[index];
        if (!path.steps || !path.origin || path.conv_steps) return std::nullopt;
    } else if (!PoolsSequenceSteps(config, index) &&
               config.layers[index].type != gui::NodeType::AttentivePool) {
        return std::nullopt;
    }
    std::vector<bool> padded;
    if (config.HasFields()) {
        if (StepsHaveOneLength(config, ResolveSequencePaths(config).inputs[index])) return std::nullopt;
        const auto reaching = DomainsReachingLayers(config);
        for (const auto& domains : reaching) padded.push_back(!domains.empty());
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

// The routes of the layers that make lengths (TOFIX251 251.16), added to
// `routed` (LengthReaderModules'): the k-th SequenceLengthsBySlotReader
// module is the k-th such layer (MakesSequenceLengths); it reads the text's
// lengths on slot 0 (its tokens) and its frames part's on slot 1 (the frame
// count). A reader that only a made domain reaches reads the made lengths:
// made_by its maker's module, handed on after that module's forward. Nothing
// for a graph without such a layer.
template <class ModuleAt>
void AddMadeSequenceLengthsRoutes(const TrainingConfiguration& config, size_t module_count, ModuleAt module_at,
                                  std::vector<SequenceLengthsRoute>& routed) {
    std::vector<size_t> maker_layers, maker_modules;
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (MakesSequenceLengths(config, i)) maker_layers.push_back(i);
    if (maker_layers.empty()) return;
    for (size_t m = 0; m < module_count; ++m)
        if (dynamic_cast<SequenceLengthsBySlotReader*>(module_at(m)) && dynamic_cast<SequenceLengthsMaker*>(module_at(m)))
            maker_modules.push_back(m);
    if (maker_modules.size() != maker_layers.size()) {
        spdlog::warn("ModelBuilder: {} layers make sequence lengths but the model has {} modules that make them; "
                     "the layers after them read every frame",
                     maker_layers.size(), maker_modules.size());
        return;
    }
    const auto fields = FieldsReachingLayers(config);
    for (size_t k = 0; k < maker_layers.size(); ++k) {
        const CompiledLayer& layer = config.layers[maker_layers[k]];
        std::optional<size_t> tokens = FieldIndex(config, config.FieldOfType(kTextType));
        const auto& reaching = fields[maker_layers[k]];
        if (!tokens || std::find(reaching.begin(), reaching.end(), *tokens) == reaching.end())
            tokens = reaching.empty() ? std::nullopt : std::optional<size_t>(reaching.front());
        if (tokens) routed.push_back({maker_modules[k], *tokens, LengthRegulatorModule::kTokenLengthsSlot});
        if (const auto frames = FieldIndex(config, layer.frames_part))
            routed.push_back({maker_modules[k], *frames, LengthRegulatorModule::kFrameLengthsSlot});
    }
    // The readers after a maker (no part's rows reach them, so
    // LengthReaderModules gave them no route): the k-th SequenceLengthReader
    // module is the k-th layer that takes lengths, as it pairs them.
    const auto made_by = LayersMadeSequenceLengthsBy(config);
    const std::vector<size_t> reader_modules = SequenceLengthReaderModules(module_count, module_at);
    std::vector<size_t> reader_layers;
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (TakesSequenceLengths(config, i)) reader_layers.push_back(i);
    if (reader_modules.size() != reader_layers.size()) return;
    for (size_t r = 0; r < reader_layers.size(); ++r) {
        const auto& maker = made_by[reader_layers[r]];
        if (!maker) continue;
        const size_t k = static_cast<size_t>(std::find(maker_layers.begin(), maker_layers.end(), *maker) -
                                             maker_layers.begin());
        if (k >= maker_modules.size()) continue;
        if (const auto frames = FieldIndex(config, config.layers[*maker].frames_part))
            routed.push_back({reader_modules[r], *frames, 0, maker_modules[k]});
    }
}

// The routes of the layers of `type`, each built as one `SlotReader`, that
// read whole parts' lengths by slot: `parts_of` pairs the parts a layer reads
// (null: the batch has none) with their slots. Nothing for a graph without such
// a layer.
using PartSlots = std::vector<std::pair<const CompiledFieldPin*, size_t>>;
template <class SlotReader, class PartsOf, class ModuleAt>
void AddPartLengthsRoutes(const TrainingConfiguration& config, gui::NodeType type, const char* layer_name,
                          PartsOf parts_of, size_t module_count, ModuleAt module_at, std::vector<SequenceLengthsRoute>& routed) {
    std::vector<const CompiledLayer*> layers;
    for (const CompiledLayer& layer : config.layers)
        if (layer.type == type) layers.push_back(&layer);
    if (layers.empty()) return;
    std::vector<size_t> modules;
    for (size_t m = 0; m < module_count; ++m)
        if (dynamic_cast<SlotReader*>(module_at(m))) modules.push_back(m);
    if (modules.size() != layers.size()) {
        spdlog::warn("ModelBuilder: {} {} layers but the model has {} modules of them; they read every step as real",
                     layers.size(), layer_name, modules.size());
        return;
    }
    for (size_t i = 0; i < modules.size(); ++i)
        for (const auto& [part, slot] : parts_of(*layers[i]))
            if (const auto field = FieldIndex(config, part)) routed.push_back({modules[i], *field, slot});
}

// A Monotonic Alignment (TOFIX251 251.16a, design tofix251_s16 section 12)
// reads the text's lengths (its Means are one per character) and the audio
// part's (its Frames: Compile's A3 holds that they come from a pin of sounds).
// Its Durations make no lengths of their own: the layers after it read the
// text's. A Duration Average (251.20b) reads the text's in Speak, where only
// its Predicted is given. An Apply Mask (251.21d) reads its sound's.
template <class ModuleAt>
void AddSlotSequenceLengthsRoutes(const TrainingConfiguration& config, size_t module_count, ModuleAt module_at,
                                  std::vector<SequenceLengthsRoute>& routed) {
    AddPartLengthsRoutes<MonotonicAlignmentModule>(
        config, gui::NodeType::MonotonicAlignment, "Monotonic Alignment",
        [&config](const CompiledLayer& layer) -> PartSlots {
            return {{config.FieldOfType(kTextType), MonotonicAlignmentModule::kTokenLengthsSlot},
                    {config.AlignedSound(layer), MonotonicAlignmentModule::kFrameLengthsSlot}};
        },
        module_count, module_at, routed);
    AddPartLengthsRoutes<DurationAverageModule>(
        config, gui::NodeType::DurationAverage, "Duration Average",
        [&config](const CompiledLayer&) -> PartSlots { return {{config.FieldOfType(kTextType), DurationAverageModule::kTokenLengthsSlot}}; },
        module_count, module_at, routed);
    AddPartLengthsRoutes<ApplyMaskModule>(
        config, gui::NodeType::ApplyMask, "Apply Mask",
        [&config](const CompiledLayer&) -> PartSlots { return {{config.FieldNamed(kSoundPart), ApplyMaskModule::kSoundLengthsSlot}}; },
        module_count, module_at, routed);
}

// Routes the run's lengths to the modules of the layers that read them, each
// with the input its lengths come from (IExecutableModel::RouteSequenceLengths),
// and the pad id a forward without a batch's lengths reads them with
// (IExecutableModel::SetTokenPadId).
inline void RouteSequenceLengths(IExecutableModel& model, const TrainingConfiguration& config) {
    auto routed = LengthReaderModules(SequenceLengthReaderInputs(config), model.LayerCount(),
                                      [&model](size_t m) { return model.LayerModule(m); }, "ModelBuilder");
    AddMadeSequenceLengthsRoutes(config, model.LayerCount(), [&model](size_t m) { return model.LayerModule(m); },
                                 routed);
    AddSlotSequenceLengthsRoutes(config, model.LayerCount(), [&model](size_t m) { return model.LayerModule(m); },
                                 routed);
    // GraphExecutableModel maps each layer to its module at the same
    // index. Keep the single-input reader flags and saved indices intact.
    for (const auto& cross : CrossAttentionLengthInputs(config)) {
        if (!cross.refusal.empty()) throw std::invalid_argument(cross.refusal);
        if (cross.layer >= model.LayerCount() || !dynamic_cast<CrossAttentionModule*>(model.LayerModule(cross.layer)))
            throw std::invalid_argument("Cross Attention cannot route Key and Value lengths to the compiled layer");
        routed.push_back({cross.layer, cross.key.field, CrossAttentionModule::kKeyLengthsSlot, cross.key.made_by});
        routed.push_back({cross.layer, cross.value.field, CrossAttentionModule::kValueLengthsSlot, cross.value.made_by});
    }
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
// named in padded_targets, for every loss of the run (251.15). The layers
// that read a part's lengths on a slot (TOFIX251 251.16 / 251.16a / 251.20b /
// 251.21d: a Length Regulator and a Duration Average their text's, a Monotonic
// Alignment its text's and its audio's, an Apply Mask its sound's, as
// AddMadeSequenceLengthsRoutes / AddSlotSequenceLengthsRoutes route them)
// are that part's slot_reader_nodes, and each Length Regulator's made lengths
// with the readers only they reach are in made_lengths (design tofix251_s16
// section 28).
inline void AddSequenceLengthsToExport(const TrainingConfiguration& config, CodeExportOptions& options) {
    options.packed_layer_nodes.clear();
    options.named_inputs.clear();
    options.made_lengths.clear();
    options.padded_targets.clear();
    if (config.HasFields()) {
        options.token_pad_id.reset();
        options.lengths_argument = false;
        std::vector<std::string> pins;
        for (const CompiledFieldPin& field : config.fields) pins.push_back(field.name);
        const std::vector<std::string> names = ExportPartNames(pins);
        const auto name_of = [&](const std::string& part) {
            const auto field = FieldIndex(config, part);
            return field ? names[*field] : part;
        };
        // A target the model makes (TOFIX251 251.16a) is no part: the
        // forward returns it (the export's made target).
        for (const CompiledLoss& loss : RunLosses(config))
            if (loss.target_padded && !loss.target_part.empty() && LossReadsTargetLengths(loss.type) &&
                std::find(options.padded_targets.begin(), options.padded_targets.end(), name_of(loss.target_part)) ==
                    options.padded_targets.end())
                options.padded_targets.push_back(name_of(loss.target_part));
        const auto input = LayersSequenceLengthsInput(config);
        const CompiledFieldPin* const text = config.FieldOfType(kTextType);
        for (size_t f = 0; f < config.fields.size(); ++f) {
            const CompiledFieldPin& field = config.fields[f];
            if (field.role != FieldRole::Input || field.pin_id < 0) continue;
            ExportNamedInput named;
            named.name = names[f];
            named.type = field.type.empty() && &field == config.SoundField() ? std::string(kSoundType) : field.type;
            named.pin_id = field.pin_id;
            for (size_t i = 0; i < input.size(); ++i)
                if (input[i] == f) named.packed_layer_nodes.push_back(config.layers[i].node_id);
            for (size_t i = 0; i < config.layers.size(); ++i) {
                const bool aligner = config.layers[i].type == gui::NodeType::MonotonicAlignment;
                const bool text_slot = aligner || MakesSequenceLengths(config, i) ||
                                       config.layers[i].type == gui::NodeType::DurationAverage;
                if ((text_slot && &field == text) || (aligner && &field == config.AlignedSound(config.layers[i])) ||
                    (config.layers[i].type == gui::NodeType::ApplyMask && field.name == kSoundPart))
                    named.slot_reader_nodes.push_back(config.layers[i].node_id);
            }
            named.pad_id = field.pad_id;
            options.named_inputs.push_back(std::move(named));
        }
        const auto made_by = LayersMadeSequenceLengthsBy(config);
        for (size_t m = 0; m < config.layers.size(); ++m) {
            if (!MakesSequenceLengths(config, m)) continue;
            ExportMadeLengths made;
            made.maker_node = config.layers[m].node_id;
            made.frames_part = name_of(config.layers[m].frames_part);
            for (size_t i = 0; i < made_by.size(); ++i)
                if (made_by[i] == m) made.reader_nodes.push_back(config.layers[i].node_id);
            options.made_lengths.push_back(std::move(made));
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
