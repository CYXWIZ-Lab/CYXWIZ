// The Mel to Audio node at Compile (TOFIX251 251.18). The graph is compiled
// without the node first (GraphCompiler::Compile): the node trains nothing, so
// all that is left is whether Speak can turn what it reads into sound.
//
// Which output it may read: exactly the one whose values a loss compares with
// the recordings' Mel, so the pin that loss's Predictions are wired from. A
// layer before an activation or a post-net makes other values than the Mel,
// though they lead to the same loss. An Output node alone is looked through:
// it hands its input on unchanged.

#include "graph_compiler.h"

#include "audio_features.h"
#include "error_codes.h"
#include "graph_node_factory.h"
#include "paired_speech_text.h"
#include "speak_plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

namespace {

using Reads = CompiledMelToAudio::Reads;

const gui::MLNode* NodeById(const std::vector<gui::MLNode>& nodes, int id) {
    const auto found = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    return found == nodes.end() ? nullptr : &*found;
}

const gui::NodeLink* LinkInto(const std::vector<gui::NodeLink>& links, int node_id) {
    const auto found =
        std::find_if(links.begin(), links.end(), [node_id](const gui::NodeLink& l) { return l.to_node == node_id; });
    return found == links.end() ? nullptr : &*found;
}

// The Data Input that shows the graph is no speech graph: one set to another
// kind of data, with no paired speech one beside it. Null while no data is
// chosen (nothing is known then).
const gui::MLNode* OtherData(const std::vector<gui::MLNode>& nodes) {
    const gui::MLNode* other = nullptr;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        if (gui::IsPairedSpeechDataInput(node)) return nullptr;
        const auto category = node.parameters.find("file_category");
        if (!other && category != node.parameters.end() && !category->second.empty()) other = &node;
    }
    return other;
}

}  // namespace

void GraphCompiler::CompileMelToAudio(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                      TrainingConfiguration& config) const {
    std::vector<const gui::MLNode*> found;
    for (const auto& node : nodes)
        if (node.type == gui::NodeType::MelToAudio) found.push_back(&node);
    std::sort(found.begin(), found.end(), [](const auto* a, const auto* b) { return a->id < b->id; });

    // The layers to hear: ", 'Frames head'", ", 'A' or 'B'", or nothing when
    // no loss trains one yet.
    const std::vector<TrainedMelOutput> trained = TrainedMelOutputs(config);
    std::string to_wire;
    for (const TrainedMelOutput& output : trained)
        if (const gui::MLNode* node = output.aligner_prior ? nullptr : NodeById(nodes, output.node_id))
            to_wire += (to_wire.empty() ? "'" : " or '") + node->name + "'";
    const std::string comma = to_wire.empty() ? "" : ", " + to_wire;
    const std::string colon = to_wire.empty() ? "" : ": " + to_wire;

    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    const gui::MLNode* feature = sound.has_feature_node ? NodeById(nodes, sound.feature_node_id) : nullptr;
    const gui::MLNode* other_data = OtherData(nodes);
    const bool speech = std::any_of(nodes.begin(), nodes.end(), gui::IsPairedSpeechDataInput);
    // A graph that compiles with no Data Input at all (reinforcement learning).
    const bool no_data = !config.HasErrors() && std::none_of(nodes.begin(), nodes.end(), [](const gui::MLNode& n) {
        return n.type == gui::NodeType::DataInput;
    });
    // Without a plan (another error came first) what the losses read is not known.
    const bool planned = !config.graph_plan.nodes.empty();

    for (const gui::MLNode* node : found) {
        CompiledMelToAudio compiled;
        compiled.node_id = node->id;
        compiled.name = node->name;
        const std::string name = "Mel to Audio '" + node->name + "'";
        const auto refuse = [&](std::string why, auto code) {
            if (!compiled.problem.empty()) return;
            compiled.problem = std::move(why);
            config.issues.push_back({IssueLevel::Error, node->id, node->name, compiled.problem, code});
        };

        // What it reads.
        const gui::NodeLink* wire = LinkInto(links, node->id);
        const gui::MLNode* from = wire ? NodeById(nodes, wire->from_node) : nullptr;
        for (size_t guard = 0; from && from->type == gui::NodeType::Output && guard < nodes.size(); ++guard) {
            wire = LinkInto(links, from->id);
            from = wire ? NodeById(nodes, wire->from_node) : nullptr;
        }
        if (from) {
            compiled.from_node_id = from->id;
            compiled.from_pin_id = wire->from_pin;
            compiled.from_name = from->name;
            compiled.reads = IsModelNode(*from) ? Reads::Model : Reads::Data;
            // A data step the audio part comes through (the Mel node, its
            // Normalize), or the Data Loader's audio pin itself.
            const gui::MLNode* at = from;
            int pin = wire->from_pin;
            for (size_t guard = 0; compiled.reads == Reads::Data && guard < nodes.size(); ++guard) {
                if (at->type == gui::NodeType::DataLoader) {
                    for (const auto& out : at->outputs)
                        if (out.id == pin && out.name == kSpeechAudioField) compiled.reads = Reads::Recording;
                    break;
                }
                const gui::NodeLink* into = LinkInto(links, at->id);
                at = into ? NodeById(nodes, into->from_node) : nullptr;
                if (!at || IsModelNode(*at)) break;
                pin = into->from_pin;
            }
            for (const CompiledLayer& layer : config.layers)
                if (layer.node_id == from->id && layer.output_shape.size() == 2)
                    compiled.values = layer.output_shape.back();
        }

        if (const std::string setting = ReadMelToAudioNode(*node, compiled); !setting.empty())
            refuse(name + ": " + setting, errors::Compiler::InvalidParameter);
        if (node != found.front())
            refuse(name + " is a second one, and a model has one sound: '" + found.front()->name +
                       "' is already there. Delete one of them.",
                   errors::Compiler::InvalidConnectivity);
        if (other_data)
            refuse(name + " needs a model trained on recordings with their text, and '" + other_data->name +
                       "' is not paired speech. Delete the node, or load a table of recordings and their text.",
                   errors::Compiler::InvalidConnectivity);
        if (no_data)
            refuse(name + " needs a model trained on recordings with their text, and this graph has no Data Input. "
                          "Delete the node.",
                   errors::Compiler::InvalidConnectivity);
        const bool no_mel = feature ? sound.feature_type != AudioFeatureType::MelSpectrogram
                                    : planned || std::none_of(nodes.begin(), nodes.end(), [](const gui::MLNode& n) {
                                          return n.type == gui::NodeType::MelSpectrogram;
                                      });
        if (speech && no_mel)
            refuse(name + " reads its settings from a Mel Spectrogram node, and the recordings go through " +
                       (feature ? "'" + feature->name + "', which is none." : std::string("none.")) +
                       " Put a Mel Spectrogram on the Data Loader's audio pin.",
                   errors::Compiler::InvalidConnectivity);
        if (!from)
            refuse(name + " has nothing on its Mel pin: wire the layer trained against the Mel" + comma +
                       (to_wire.empty() ? " or delete the node." : ", or delete the node."),
                   errors::Compiler::InvalidConnectivity);
        if (compiled.reads == Reads::Recording)
            refuse(name + " reads the recording's own Mel from '" + compiled.from_name +
                       "'. Speak has only a text, no recording: wire the layer that makes the Mel" + comma + ".",
                   errors::Compiler::InvalidConnectivity);
        if (compiled.reads == Reads::Data)
            refuse(name + " reads '" + compiled.from_name +
                       "', which the model does not make: wire the layer that makes the Mel" + comma + ".",
                   errors::Compiler::InvalidConnectivity);
        if (const std::string no_sound = MelIsNoSound(sound.deltas, sound.options); speech && !no_sound.empty())
            refuse(name + " needs the plain Mel, and '" + (feature ? feature->name : std::string()) + "' " + no_sound + ".",
                   errors::Compiler::InvalidParameter);

        if (speech && from && planned) {
            const auto output = std::find_if(trained.begin(), trained.end(), [&](const TrainedMelOutput& t) {
                return t.pin_id == compiled.from_pin_id;
            });
            const std::string wire_it = " Wire the layer trained against the Mel" + colon + ".";
            const auto bins = static_cast<size_t>(sound.spec.n_mels);
            if (output == trained.end() && compiled.values > 0 && compiled.values != bins)
                refuse(name + " reads '" + compiled.from_name + "', which gives " + std::to_string(compiled.values) +
                           (compiled.values == 1 ? " value" : " values") + " a frame, and '" +
                           (feature ? feature->name : std::string()) + "' makes " + std::to_string(bins) + "." + wire_it,
                       errors::Compiler::TensorShapeMismatch);
            if (output == trained.end())
                refuse(name + " reads '" + compiled.from_name + "', which no loss trains against the recordings." + wire_it,
                       errors::Compiler::InvalidConnectivity);
            else if (output->aligner_prior)
                refuse(name + " reads '" + compiled.from_name +
                           "', which only trains the Monotonic Alignment and is never spoken." + wire_it,
                       errors::Compiler::InvalidConnectivity);
        }
        config.mel_to_audio.push_back(std::move(compiled));
    }

    // Whether Speak can use the graph as a whole (its Length Regulators'
    // Predicted durations, what else the Mel is made from).
    CompiledMelToAudio& heard = config.mel_to_audio.front();
    if (config.HasErrors() || !speech) return;
    try {
        (void)BuildSpeakPlan(config);
        config.issues.push_back({IssueLevel::Info, heard.node_id, heard.name,
                                 "Speak can use this model: it runs the text through the graph to '" + heard.from_name +
                                     "', and '" + heard.name + "' makes the sound.",
                                 {}});
    } catch (const std::runtime_error& e) {
        heard.problem = e.what();
        config.issues.push_back(
            {IssueLevel::Warning, heard.node_id, heard.name, heard.problem, errors::Compiler::InvalidConnectivity});
    }
}

}  // namespace cyxwiz
