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
// A Duration Average's.
enum AverageInput : size_t { kValues = 0, kWeights = 1, kAverageDurations = 2, kAveragePredicted = 3 };

int InputPin(const CompiledGraphNode& node, size_t input) {
    return input < node.input_pin_ids.size() ? node.input_pin_ids[input] : -1;
}

// The node's input pins that only a recording fills, and the pin a trained head
// fills in their place when speaking. Neither: the node reads the text's side.
struct RecordingInputs {
    std::vector<int> pins;
    int predicted = -1;
};
RecordingInputs RecordingInputsOf(const CompiledGraphNode& node) {
    if (node.type == gui::NodeType::LengthRegulator)
        return {{InputPin(node, kDurations)}, InputPin(node, kPredicted)};
    if (node.type == gui::NodeType::DurationAverage)
        return {{InputPin(node, kValues), InputPin(node, kWeights), InputPin(node, kAverageDurations)},
                InputPin(node, kAveragePredicted)};
    return {};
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
    // Durations and a measured pitch are what Speak has not: a node with a
    // head to predict them does without.
    const auto left_out = [&](const CompiledGraphEdge& edge) {
        const CompiledGraphNode* node = NodeOf(plan, edge.to_node_id);
        if (!node) return false;
        const RecordingInputs recorded = RecordingInputsOf(*node);
        return std::find(recorded.pins.begin(), recorded.pins.end(), edge.to_pin_id) != recorded.pins.end() &&
               Wired(plan, node->node_id, recorded.predicted);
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

// An output trained against the recordings: the link into its loss, and what
// it is made from.
struct MelOutput {
    TrainedMelOutput trained;
    CompiledGraphEdge link;
    Ancestors ancestors;
};

// `edge`, or the one into the Output node it leaves: an Output node hands its
// input on and is no layer.
CompiledGraphEdge PastOutputNodes(const CompiledGraphPlan& plan, CompiledGraphEdge edge) {
    for (size_t guard = 0; guard < plan.nodes.size(); ++guard) {
        const CompiledGraphNode* from = NodeOf(plan, edge.from_node_id);
        if (!from || from->type != gui::NodeType::Output) break;
        const auto into = std::find_if(plan.edges.begin(), plan.edges.end(),
                                       [&](const auto& e) { return e.to_node_id == from->node_id; });
        if (into == plan.edges.end()) break;
        edge = *into;
    }
    return edge;
}

std::vector<MelOutput> OutputsTrainedOnRecordings(const TrainingConfiguration& config) {
    const CompiledGraphPlan& plan = config.graph_plan;
    std::vector<MelOutput> outputs;
    for (size_t i = 0; i < config.losses.size(); ++i) {
        const CompiledLoss& loss = config.losses[i];
        const CompiledFieldPin* const learns = config.FieldNamed(loss.target_part);
        if (!learns || learns->type != kSoundType) continue;
        const auto link = std::find_if(plan.edges.begin(), plan.edges.end(), [&](const auto& edge) {
            return edge.to_node_id == loss.node_id && edge.to_pin_id == loss.prediction_pin_id;
        });
        if (link == plan.edges.end()) continue;
        MelOutput output{{}, *link, AncestorsOf(config, *link)};
        const CompiledGraphEdge made = PastOutputNodes(plan, *link);
        output.trained = {made.from_node_id, made.from_pin_id, false};
        output.trained.aligner_prior =
            std::any_of(output.ancestors.nodes.begin(), output.ancestors.nodes.end(), [&](int id) {
                const auto layer = LayerOf(config, id);
                return layer && config.layers[*layer].aligner_prior;
            });
        outputs.push_back(std::move(output));
    }
    return outputs;
}

// The one place that says which output is the model's Mel: the one its Mel to
// Audio node reads; without the node, the one output trained against the
// recordings (the audio part), the aligner's prior left out.
MelOutput FindMelOutput(const TrainingConfiguration& config) {
    const CompiledGraphPlan& plan = config.graph_plan;
    std::vector<MelOutput> outputs = OutputsTrainedOnRecordings(config);
    const CompiledMelToAudio* node = config.mel_to_audio.empty() ? nullptr : &config.mel_to_audio.front();
    std::erase_if(outputs, [node](const MelOutput& output) {
        return output.trained.aligner_prior || (node && output.trained.pin_id != node->from_pin_id);
    });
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
                    ", and nothing says which one is the Mel to hear. Add a Mel to Audio node on the one to hear, or keep one "
                    "of these losses, and train again");
    }
    return std::move(outputs.front());
}

}  // namespace

std::vector<TrainedMelOutput> TrainedMelOutputs(const TrainingConfiguration& config) {
    std::vector<TrainedMelOutput> trained;
    for (const MelOutput& output : OutputsTrainedOnRecordings(config)) trained.push_back(output.trained);
    return trained;
}

SpeakPlan BuildSpeakPlan(const TrainingConfiguration& config) {
    const CompiledGraphPlan& plan = config.graph_plan;
    if (!config.FieldOfType(kTextType) || !config.FieldOfType(kSoundType) || !plan.available)
        CannotSpeak(kNotTrainedOnSpeech);
    MelOutput output = FindMelOutput(config);
    const Ancestors& needed = output.ancestors;
    // Of several texts or categories, the one that the Mel is made from.
    const auto read_of_type = [&](const char* type) {
        const auto read = std::find_if(config.fields.begin(), config.fields.end(),
                                       [&](const CompiledFieldPin& part) { return part.type == type && needed.parts.count(part.pin_id); });
        return read == config.fields.end() ? config.FieldOfType(type) : &*read;
    };
    const CompiledFieldPin* const text = read_of_type(kTextType);

    SpeakPlan speak;
    speak.mel_output = NameOf(plan, output.link.from_node_id);
    for (const CompiledGraphNode& node : plan.nodes) {
        const bool regulator = node.type == gui::NodeType::LengthRegulator;
        if (!needed.nodes.count(node.node_id) || !(regulator || node.type == gui::NodeType::DurationAverage)) continue;
        const auto layer = LayerOf(config, node.node_id);
        if (!layer) continue;
        if (!Wired(plan, node.node_id, RecordingInputsOf(node).predicted))
            CannotSpeak(regulator ? "Length Regulator '" + node.name + "' has no Predicted durations. Wire a duration "
                                    "head to its Predicted durations and train again"
                                  : "Duration Average '" + node.name + "' has no Predicted, and without a recording "
                                    "there is no pitch to measure. Wire a pitch head (a Time Distributed with 1 unit, "
                                    "from the text before the Add) to its Predicted and into an MSE Loss whose "
                                    "Targets are this node's output, and train again");
        (regulator ? speak.regulators : speak.averages).push_back(*layer);
    }
    // Speaking gives one text and one speaker.
    const CompiledFieldPin* const speaker = read_of_type(kCategoryType);
    for (const CompiledFieldPin& part : config.fields) {
        const auto read = needed.parts.find(part.pin_id);
        if (read == needed.parts.end() || &part == text) continue;
        if (&part == speaker) {
            speak.reads_speaker = true;
            speak.speaker = part.name;
            continue;
        }
        CannotSpeak(NameOf(plan, read->second) + " reads the " +
                    (part.type == kSoundType        ? std::string("recording")
                     : part.type == kNumberListType ? std::string("durations")
                                                    : "part '" + part.name + "'") +
                    " to make the Mel, and there is none when speaking. Lead only the text and the speaker into "
                    "the Mel output " + speak.mel_output + ", and train again");
    }
    speak.text = text->name;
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
    for (CompiledGraphNode& node : part.nodes) {
        const RecordingInputs recorded = RecordingInputsOf(node);
        node.optional_input_pin_ids.insert(node.optional_input_pin_ids.end(), recorded.pins.begin(), recorded.pins.end());
    }
    part.edges = needed.edges;
    std::erase_if(part.heads, [loss](const CompiledLossHead& head) { return head.loss_node_id != loss; });
    for (CompiledFieldPin& field : part.field_pins)
        field.role = needed.parts.count(field.pin_id) ? FieldRole::Input : FieldRole::Unwired;
    part.optimizer_node_id = -1;
    return speak;
}

}  // namespace cyxwiz
