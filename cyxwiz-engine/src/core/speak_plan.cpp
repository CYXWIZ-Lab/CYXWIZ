#include "speak_plan.h"

#include "paired_speech_text.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

namespace {

[[noreturn]] void CannotSpeak(const std::string& why) { throw std::runtime_error("This model cannot speak: " + why); }

const CompiledGraphNode* NodeOf(const CompiledGraphPlan& plan, int id) {
    const auto found =
        std::find_if(plan.nodes.begin(), plan.nodes.end(), [id](const auto& node) { return node.node_id == id; });
    return found == plan.nodes.end() ? nullptr : &*found;
}

std::string NameOf(const CompiledGraphPlan& plan, int id) {
    const CompiledGraphNode* node = NodeOf(plan, id);
    return "'" + (node ? node->name : "node " + std::to_string(id)) + "'";
}

std::optional<size_t> LayerOf(const TrainingConfiguration& config, int id) {
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (config.layers[i].node_id == id) return i;
    return std::nullopt;
}

// A Length Regulator's input pins, in the node's order.
enum RegulatorInput : size_t { kEncodings = 0, kDurations = 1, kPredicted = 2 };

int InputPin(const CompiledGraphNode& node, size_t input) {
    return input < node.input_pin_ids.size() ? node.input_pin_ids[input] : -1;
}

bool Wired(const CompiledGraphPlan& plan, int node, int pin) {
    return std::any_of(plan.edges.begin(), plan.edges.end(),
                       [&](const auto& edge) { return edge.to_node_id == node && edge.to_pin_id == pin; });
}

// What a node needs to speak, walked up from it: the nodes, the links between
// them, and the parts of the batch they read, each with the model's node that
// reads it.
struct Ancestors {
    std::set<int> nodes;
    std::vector<CompiledGraphEdge> edges;
    std::map<int, int> parts;  // a part's pin on the field node -> the node that reads it
};

Ancestors AncestorsOf(const TrainingConfiguration& config, const CompiledGraphEdge& output) {
    const CompiledGraphPlan& plan = config.graph_plan;
    // Durations are what Speak has not: a regulator with a head to predict
    // them does without.
    const auto left_out = [&](const CompiledGraphEdge& edge) {
        const CompiledGraphNode* node = NodeOf(plan, edge.to_node_id);
        return node && node->type == gui::NodeType::LengthRegulator && edge.to_pin_id == InputPin(*node, kDurations) &&
               Wired(plan, node->node_id, InputPin(*node, kPredicted));
    };
    const auto in_model = [&](int id) {
        return LayerOf(config, id) || std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(), id) !=
                                          config.graph_op_node_ids.end();
    };
    Ancestors found;
    struct Step {
        CompiledGraphEdge edge;
        int reader;  // the model's node below the edge, past any data steps
    };
    std::vector<Step> steps{{output, output.to_node_id}};
    while (!steps.empty()) {
        const Step step = steps.back();
        steps.pop_back();
        found.edges.push_back(step.edge);
        const int from = step.edge.from_node_id;
        if (from == plan.field_node_id) {
            found.parts.emplace(step.edge.from_pin_id, step.reader);
            continue;
        }
        if (!found.nodes.insert(from).second) continue;
        for (const CompiledGraphEdge& edge : plan.edges)
            if (edge.to_node_id == from && !left_out(edge)) steps.push_back({edge, in_model(from) ? from : step.reader});
    }
    return found;
}

// The Mel output: the loss it trains with, and the link into it.
struct MelOutput {
    size_t loss = 0;
    CompiledGraphEdge link;
    Ancestors ancestors;
};

// The one place that says which output is the model's Mel. A node of the graph
// that names the Mel output explicitly is to be looked for first, here; without
// one, it is the one output trained against the recordings (the audio part),
// the aligner's prior left out.
MelOutput FindMelOutput(const TrainingConfiguration& config) {
    const CompiledGraphPlan& plan = config.graph_plan;
    std::vector<MelOutput> outputs;
    for (size_t i = 0; i < config.losses.size(); ++i) {
        const CompiledLoss& loss = config.losses[i];
        if (loss.target_part != kSpeechAudioField) continue;
        const auto link = std::find_if(plan.edges.begin(), plan.edges.end(), [&](const auto& edge) {
            return edge.to_node_id == loss.node_id && edge.to_pin_id == loss.prediction_pin_id;
        });
        if (link == plan.edges.end()) continue;
        MelOutput output{i, *link, AncestorsOf(config, *link)};
        const bool prior =
            std::any_of(output.ancestors.nodes.begin(), output.ancestors.nodes.end(), [&](int id) {
                const auto layer = LayerOf(config, id);
                return layer && config.layers[*layer].aligner_prior;
            });
        if (!prior) outputs.push_back(std::move(output));
    }
    if (outputs.empty())
        CannotSpeak("none of its outputs is trained against the recordings. Wire the layer that gives the Mel into a "
                    "loss whose Targets come from the Data Loader's audio pin, and train again");
    if (outputs.size() > 1) {
        std::string names;
        for (size_t i = 0; i < outputs.size(); ++i)
            names += (i == 0 ? "" : i + 1 == outputs.size() ? " and " : ", ") +
                     NameOf(plan, outputs[i].link.from_node_id) + " (loss " +
                     NameOf(plan, outputs[i].link.to_node_id) + ")";
        CannotSpeak(std::to_string(outputs.size()) + " of its outputs are trained against the recordings, " + names +
                    ", and nothing says which one is the Mel to hear. Keep one of these losses and train again");
    }
    return std::move(outputs.front());
}

}  // namespace

SpeakPlan BuildSpeakPlan(const TrainingConfiguration& config) {
    const CompiledGraphPlan& plan = config.graph_plan;
    const CompiledFieldPin* text = config.FieldNamed(kSpeechTextField);
    if (!text || !config.FieldNamed(kSpeechAudioField) || !plan.available)
        CannotSpeak("it was not trained on speech. Speak needs a model trained on recordings with their text (a "
                    "paired speech Data Input)");
    MelOutput output = FindMelOutput(config);
    const Ancestors& needed = output.ancestors;

    SpeakPlan speak;
    speak.mel_output = NameOf(plan, output.link.from_node_id);
    for (const CompiledGraphNode& node : plan.nodes) {
        if (!needed.nodes.count(node.node_id) || node.type != gui::NodeType::LengthRegulator) continue;
        const auto layer = LayerOf(config, node.node_id);
        if (!layer) continue;
        if (!Wired(plan, node.node_id, InputPin(node, kPredicted)))
            CannotSpeak("Length Regulator '" + node.name + "' has no Predicted durations. Wire a duration head to its "
                        "Predicted durations and train again");
        speak.regulators.push_back(*layer);
    }
    for (const CompiledFieldPin& part : config.fields) {
        const auto read = needed.parts.find(part.pin_id);
        if (read == needed.parts.end()) continue;
        if (part.name == kSpeechSpeakerField) speak.reads_speaker = true;
        if (part.name == kSpeechAudioField || part.name == kSpeechDurationsField)
            CannotSpeak(NameOf(plan, read->second) + " reads the " +
                        (part.name == kSpeechAudioField ? std::string("recording") : std::string("durations")) +
                        " to make the Mel, and there is none when speaking. Lead only the text and the speaker into "
                        "the Mel output " + speak.mel_output + ", and train again");
    }
    if (speak.regulators.empty() || !needed.parts.count(text->pin_id))
        CannotSpeak("its Mel output " + speak.mel_output + " does not come from the text through a Length Regulator. "
                    "Add one after the text's layers and train again");

    // The part to run: the plan's own order, its other heads and parts left out.
    CompiledGraphPlan& part = speak.plan;
    part = plan;
    const int loss = output.link.to_node_id;
    std::erase_if(part.nodes, [&](const CompiledGraphNode& node) {
        return !needed.nodes.count(node.node_id) && node.node_id != loss && node.node_id != plan.field_node_id;
    });
    for (CompiledGraphNode& node : part.nodes)
        if (node.type == gui::NodeType::LengthRegulator)
            node.optional_input_pin_ids.push_back(InputPin(node, kDurations));
    part.edges = needed.edges;
    std::erase_if(part.heads, [loss](const CompiledLossHead& head) { return head.loss_node_id != loss; });
    for (CompiledFieldPin& field : part.field_pins)
        field.role = needed.parts.count(field.pin_id) ? FieldRole::Input : FieldRole::Unwired;
    part.optimizer_node_id = -1;
    return speak;
}

}  // namespace cyxwiz
