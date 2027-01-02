#include "sound_steps_compile.h"

#include "audio_features.h"
#include "data_types.h"
#include "error_codes.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"

#include <algorithm>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

void Report(TrainingConfiguration& config, IssueLevel level, const gui::MLNode& on, std::string words,
            const char* code = errors::Compiler::InvalidConnectivity) {
    config.issues.push_back({level, on.id, on.name, std::move(words), code});
}

std::string Quoted(const gui::MLNode& node) { return "'" + node.name + "'"; }

// The steps on whole recordings `steps` are run when the recordings are prepared,
// before anything else reads them, and there is one prepared set: so one node of
// each kind, on the recordings themselves or on what the other left, and nothing
// that reads them past the last.
void CheckRecordingStepPlaces(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links, const std::vector<const gui::MLNode*>& all) {
    struct Words {
        const char* name;    // of the node type
        const char* does;    // "a run ..."
        const char* effect;  // "'...', which ... for the whole run"
    };
    const auto words = [](gui::NodeType type) {
        return type == gui::NodeType::VoiceActivity
                   ? Words{"Voice Activity", "takes the silence out", "takes the silence out of them"}
                   : Words{"Even Out the Level", "evens out the level", "evens out their level"};
    };
    std::vector<const gui::MLNode*> steps;
    for (const gui::MLNode* node : all) {
        const auto same = std::find_if(steps.begin(), steps.end(), [node](const gui::MLNode* step) { return step->type == node->type; });
        if (same == steps.end()) {
            steps.push_back(node);
            continue;
        }
        Report(config, IssueLevel::Error, *node,
               Quoted(*node) + ": the graph has another " + words(node->type).name + " node, " + Quoted(**same) + ", and a run " +
                   words(node->type).does + " once: keep one of them");
    }

    const gui::MLNode* on_the_recordings = nullptr;
    for (const gui::MLNode* step : steps) {
        const gui::MLNode& node = *step;
        const gui::NodeLink* recordings = LinkInto(node, 0, links);
        const gui::MLNode* from = recordings ? NodeById(nodes, recordings->from_node) : nullptr;
        if (!from) continue;  // an unwired pin is the required-input check's
        const bool after_step = IsRecordingStepNode(from->type);
        if (!after_step && from->type != gui::NodeType::DataLoader && from->type != gui::NodeType::DataSplit &&
            from->type != gui::NodeType::DataInput) {
            Report(config, IssueLevel::Error, node,
                   Quoted(node) + " comes after " + Quoted(*from) + ", and a run " + words(node.type).does +
                       " of the recordings before anything else reads them: wire it from the Data Loader, and " + Quoted(*from) + " after it");
            continue;
        }
        if (const std::string type = gui::SavedPinType(*from, recordings->from_pin); !type.empty() && type != kSoundType) {
            const auto taken = std::find_if(from->outputs.begin(), from->outputs.end(),
                                            [&](const gui::NodePin& pin) { return pin.id == recordings->from_pin; });
            Report(config, IssueLevel::Error, node,
                   Quoted(node) + " reads the pin '" + taken->name + "' of " + Quoted(*from) + ", and a run " + words(node.type).does +
                       " of recordings: wire it from a pin of type Sound");
            continue;
        }
        if (!after_step) {
            if (on_the_recordings) {
                Report(config, IssueLevel::Error, node,
                       Quoted(*on_the_recordings) + " and " + Quoted(node) + " both read the recordings as they are, and a run does one after the "
                           "other: wire " + Quoted(node) + " from " + Quoted(*on_the_recordings));
                continue;
            }
            on_the_recordings = step;
        }
        for (const auto& link : links) {
            if (link.from_pin != recordings->from_pin || link.to_node == node.id) continue;
            const gui::MLNode* reader = NodeById(nodes, link.to_node);
            // A loss's Targets are the prepared features, made from what the steps leave.
            const gui::NodePin* targets = reader ? LossTargetsPin(*reader) : nullptr;
            if (!reader || IsRecordingStepNode(reader->type) || (targets && link.to_pin == targets->id)) continue;
            Report(config, IssueLevel::Error, *reader,
                   Quoted(*reader) + " reads the recordings before " + Quoted(node) + ", which " + words(node.type).effect +
                       " for the whole run: wire it from " + Quoted(node));
        }
    }
}

// Of `nodes`, a Normalize before `feature` and an Audio Augmentation after it.
void CheckAround(TrainingConfiguration& config, const gui::MLNode& feature, const std::vector<const gui::MLNode*>& nodes,
                 const std::vector<gui::NodeLink>& links) {
    for (const gui::MLNode* node : nodes) {
        if (node->type == gui::NodeType::Normalize && CollectReachableNodeIds(node->id, links).count(feature.id)) {
            Report(config, IssueLevel::Error, *node,
                   Quoted(*node) + " comes before " + Quoted(feature) + ", and a run scales the features " + Quoted(feature) +
                       " makes, after it: put the Normalize after " + Quoted(feature));
        } else if (node->type == gui::NodeType::AudioAugmentation && CollectReachableNodeIds(feature.id, links).count(node->id)) {
            Report(config, IssueLevel::Error, *node,
                   Quoted(*node) + " comes after " + Quoted(feature) + ", and a run puts its gain, echo and noise on the waveforms before the "
                       "feature node (its masks on the features after Normalize): put it before " + Quoted(feature));
        }
    }
}

}  // namespace

const gui::NodeLink* LinkInto(const gui::MLNode& node, size_t input, const std::vector<gui::NodeLink>& links) {
    if (node.inputs.size() <= input) return nullptr;
    for (const auto& link : links)
        if (link.to_node == node.id && link.to_pin == node.inputs[input].id) return &link;
    return nullptr;
}

const gui::NodeLink* PastRecordingSteps(const gui::NodeLink* link, const std::vector<gui::MLNode>& nodes,
                                        const std::vector<gui::NodeLink>& links) {
    for (size_t i = 0; link && i < nodes.size(); ++i) {
        const gui::MLNode* from = NodeById(nodes, link->from_node);
        if (!from || !IsRecordingStepNode(from->type)) break;
        link = LinkInto(*from, 0, links);
    }
    return link;
}

std::vector<const gui::MLNode*> FeatureNodesAfter(int pin, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> found;
    std::vector<int> pins{pin};
    for (size_t i = 0; i < pins.size(); ++i) {
        for (const auto& link : links) {
            if (link.from_pin != pins[i]) continue;
            const gui::MLNode* node = NodeById(nodes, link.to_node);
            if (!node) continue;
            if (IsAudioFeatureNode(node->type) && std::find(found.begin(), found.end(), node) == found.end()) found.push_back(node);
            // Past an Audio Augmentation too: it is refused by itself.
            const bool on_sounds = IsRecordingStepNode(node->type) || node->type == gui::NodeType::AudioAugmentation;
            if (on_sounds && !node->outputs.empty() && std::find(pins.begin(), pins.end(), node->outputs.front().id) == pins.end())
                pins.push_back(node->outputs.front().id);
        }
    }
    return found;
}

std::vector<const gui::MLNode*> FeatureNodesOnSoundPins(const gui::MLNode& source, const std::vector<gui::MLNode>& nodes,
                                                        const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> found;
    for (const auto& output : source.outputs) {
        if (gui::SavedPinType(source, output.id) != kSoundType) continue;
        for (const gui::MLNode* node : FeatureNodesAfter(output.id, nodes, links))
            if (std::find(found.begin(), found.end(), node) == found.end()) found.push_back(node);
    }
    return found;
}

std::vector<const gui::MLNode*> RecordingStepsBefore(const gui::MLNode& feature, const std::vector<gui::MLNode>& nodes,
                                                     const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> before;
    const gui::NodeLink* recordings = LinkInto(feature, 0, links);
    while (recordings && before.size() < nodes.size()) {
        const gui::MLNode* step = NodeById(nodes, recordings->from_node);
        if (!step || !IsRecordingStepNode(step->type)) break;
        before.push_back(step);
        recordings = LinkInto(*step, 0, links);
    }
    std::reverse(before.begin(), before.end());
    return before;
}

void NoteLevelPlace(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    AudioPreprocessingConfig& sound) {
    if (node.type != gui::NodeType::EvenLevel || !sound.level) return;
    const gui::NodeLink* recordings = LinkInto(node, 0, links);
    const gui::MLNode* from = recordings ? NodeById(nodes, recordings->from_node) : nullptr;
    sound.level->after_voice_activity = from && from->type == gui::NodeType::VoiceActivity;
}

void CheckAudioNodeOrder(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                         const std::vector<gui::NodeLink>& links, const std::unordered_set<int>& training_path_ids) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio) return;
    std::vector<const gui::MLNode*> steps, used;
    for (const auto& node : nodes) {
        if (!training_path_ids.empty() && !training_path_ids.count(node.id)) continue;
        used.push_back(&node);
        if (!IsRecordingStepNode(node.type) || training_path_ids.empty()) continue;
        if (std::none_of(steps.begin(), steps.end(), [&node](const gui::MLNode* step) { return step->type == node.type; }))
            NoteLevelPlace(node, nodes, links, config.audio_preprocessing);
        steps.push_back(&node);
    }
    CheckRecordingStepPlaces(config, nodes, links, steps);
    if (!config.audio_preprocessing.has_feature_node) return;
    if (const gui::MLNode* feature = NodeById(nodes, config.audio_preprocessing.feature_node_id)) CheckAround(config, *feature, used, links);
}

void ReadSoundSteps(const DataPin& pin, int pin_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    const gui::MLNode& loader, const std::unordered_set<int>& training_path_ids,
                    const std::function<void(const gui::MLNode& step, TrainingConfiguration& into)>& read_step,
                    TrainingConfiguration& config) {
    const auto used = [&](const gui::MLNode* node) { return training_path_ids.empty() || training_path_ids.count(node->id) > 0; };
    std::vector<const gui::MLNode*> read, unread;
    for (const gui::MLNode* node : FeatureNodesAfter(pin_id, nodes, links)) (used(node) ? read : unread).push_back(node);
    if (read.empty() && unread.size() > 1) {
        std::string names;
        for (size_t i = 0; i < unread.size(); ++i) names += (i == 0 ? "" : i + 1 == unread.size() ? " and " : ", ") + Quoted(*unread[i]);
        Report(config, IssueLevel::Error, loader,
               names + " are linked from the pin '" + pin.name + "' of " + Quoted(loader) + ", and the model reads " +
                   (unread.size() == 2 ? "neither" : "none of them") + ": which one gives the frames durations are counted in is not clear. Keep one");
        return;
    }
    for (size_t i = 1; i < read.size(); ++i)
        Report(config, IssueLevel::Error, *read[i],
               Quoted(*read[i]) + " and " + Quoted(*read.front()) + " both turn the sounds of the pin '" + pin.name +
                   "' into features, and a pin gives one kind of them: keep one, or give " + Quoted(loader) + " a second pin that reads the same column");
    for (const gui::MLNode* node : unread)
        if (!read.empty())
            Report(config, IssueLevel::Warning, *node,
                   Quoted(*node) + " is not read: the frames come from " + Quoted(*read.front()) + ", which the model reads. Remove it");
    if (read.empty() && unread.empty()) return;

    const gui::MLNode& feature = read.empty() ? *unread.front() : *read.front();
    const std::vector<const gui::MLNode*> before = RecordingStepsBefore(feature, nodes, links);
    TrainingConfiguration of_set;  // an audio set with these steps
    of_set.preprocessing_domain = PreprocessingDomain::Audio;
    SoundSteps steps;
    for (const gui::MLNode* step : before) {
        read_step(*step, of_set);
        NoteLevelPlace(*step, nodes, links, of_set.audio_preprocessing);
        steps.node_ids.push_back(step->id);
    }
    read_step(feature, of_set);
    steps.node_ids.push_back(feature.id);
    for (ValidationIssue& issue : of_set.issues) config.issues.push_back(std::move(issue));
    if (read.empty())
        Report(config, IssueLevel::Info, feature,
               "The model does not read " + Quoted(feature) + ": its settings give each recording's frames, which durations are counted in. "
               "Its output can stay unlinked", errors::Compiler::GenericIssue);

    // Every step the pin leads to, past the chain that is read too.
    std::vector<const gui::MLNode*> on_recordings = before, behind;
    const std::unordered_set<int> after = [&] {
        std::unordered_set<int> ids;
        for (const auto& link : links) {
            if (link.from_pin != pin_id) continue;
            const auto reached = CollectReachableNodeIds(link.to_node, links);
            ids.insert(reached.begin(), reached.end());
            ids.insert(link.to_node);
        }
        return ids;
    }();
    for (const auto& node : nodes) {
        if (!after.count(node.id) || !used(&node)) continue;
        behind.push_back(&node);
        if (IsRecordingStepNode(node.type) && std::find(before.begin(), before.end(), &node) == before.end()) on_recordings.push_back(&node);
    }
    CheckRecordingStepPlaces(config, nodes, links, on_recordings);
    CheckAround(config, feature, behind, links);
    for (const gui::MLNode* node : behind)
        if (node->type == gui::NodeType::AudioAugmentation)
            Report(config, IssueLevel::Error, *node, Quoted(*node) + ": " + kAugmentationBehindAPin, errors::Compiler::UnsupportedTrainingNode);

    steps.features = std::move(of_set.audio_preprocessing);
    steps.features.clip_mode = AudioClipMode::Whole;
    config.loader_pins.sounds[pin.name] = std::move(steps);
}

}  // namespace cyxwiz
