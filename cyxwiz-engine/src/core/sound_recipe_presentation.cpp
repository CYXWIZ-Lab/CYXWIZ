#include "sound_recipe_presentation.h"

#include "audio_features.h"
#include "audio_input_presentation.h"
#include "count_text.h"
#include "data_types.h"
#include "graph_compiler.h"
#include "graph_node_factory.h"
#include "sound_index.h"
#include "sound_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace cyxwiz::sound_recipe {

namespace {

using gui::NodeType;
using recipe::Addition;
using recipe::Group;
using recipe::Row;

const gui::MLNode* NodeOf(const std::vector<gui::MLNode>& nodes, int id) {
    const auto found = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& node) { return node.id == id; });
    return found == nodes.end() ? nullptr : &*found;
}

// The node that feeds `node`'s first input; null when nothing does.
const gui::MLNode* Before(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                          const std::vector<gui::NodeLink>& links) {
    if (node.inputs.empty()) return nullptr;
    for (const auto& link : links)
        if (link.to_node == node.id && link.to_pin == node.inputs.front().id) return NodeOf(nodes, link.from_node);
    return nullptr;
}

bool HasReader(const gui::MLNode& node, const std::vector<gui::NodeLink>& links) {
    return std::any_of(links.begin(), links.end(), [&node](const gui::NodeLink& link) { return link.from_node == node.id; });
}

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

std::string Seconds(double seconds) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.1f s", seconds);
    return text;
}

std::string ActivityWords(const AudioVoiceActivity& activity, const std::optional<PreparedAudioActivity>& left) {
    std::string text = activity.trim == audio::SilenceTrim::Ends ? "Takes the silence at both ends out" : "Takes all silence out";
    if (!left || left->sample_rate <= 0) return text;
    if (left->shorter >= 0) text += ": " + CountText(static_cast<size_t>(left->shorter)) + " recordings get shorter, ";
    else text += ": ";
    return text + Seconds(static_cast<double>(left->recorded) / left->sample_rate) + " become " +
           Seconds(static_cast<double>(left->kept) / left->sample_rate);
}

std::string NormalizeWords(const GraphPreprocessingConfig& p, bool features) {
    if (p.norm_statistics == "per_bin") return "Each band, from the training recordings only";
    if (p.norm_statistics == "per_clip") return "Each recording by its own mean and spread";
    if (p.norm_statistics == "training") return "From the training recordings only";
    return std::string(features ? "Every value" : "Every sample") + ": mean " + Number(p.norm_mean) + ", spread " +
           Number(p.norm_std);
}

// The steps that a graph has at most one of, and where a new one goes.
class SoundSteps : public recipe::Steps {
public:
    explicit SoundSteps(const Input& in);

    const char* Many() const override { return "recordings"; }
    const std::string& Reason() const override { return reason_; }
    const std::vector<Row>& Rows() const override { return rows_; }
    const std::string& Subtitle() const override { return subtitle_; }
    Words GroupWords(Group group) const override;
    std::string MoveRefusal(size_t from, long long after) const override;
    int NodeBefore(long long after) const override {
        return after < 0 || after >= static_cast<long long>(whole_) ? source_ : rows_[static_cast<size_t>(after)].node_id;
    }
    int OutputOf(int node_id) const override { return node_id == source_ ? source_pin_ : -1; }
    std::vector<Addition> Additions(Group group) const override;
    std::vector<Addition> Filters() const override;

private:
    // The last node that gives recordings: the last step on them, else what
    // they come from.
    int LastOnRecordings() const { return whole_ > 0 ? rows_[whole_ - 1].node_id : source_; }
    std::string HasOne(NodeType type) const;

    std::string reason_, subtitle_;
    std::vector<Row> rows_;
    std::vector<NodeType> types_;  // of rows_
    size_t whole_ = 0;             // the first rows: steps on whole recordings
    int source_ = -1;              // the node the recordings come from: the Data Loader
    int source_pin_ = -1;          // the output they leave it by
    int feature_ = -1;             // the feature node
    bool batch_features_ = false;  // they are computed with each batch
    bool behind_a_pin_ = false;    // the recordings are those of a table's column
};

SoundSteps::SoundSteps(const Input& in) {
    if (!in.nodes || !in.links) return;
    const auto& nodes = *in.nodes;
    const auto& links = *in.links;
    const TrainingConfiguration* config = in.config;
    const cyxwiz::SoundSteps* const of_pin = config ? config->loader_pins.SoundsOf(in.pin) : nullptr;
    behind_a_pin_ = of_pin != nullptr;
    if (!config || (!behind_a_pin_ && config->preprocessing_domain != PreprocessingDomain::Audio)) {
        reason_ = "The graph is compiling; its steps show here once it has.";
        return;
    }
    const AudioPreprocessingConfig& audio = of_pin ? of_pin->features : config->audio_preprocessing;
    const auto add = [this](const gui::MLNode& node, std::string what, Group group) -> Row& {
        Row row;
        row.node_id = node.id;
        row.name = node.name;
        row.what = std::move(what);
        row.group = group;
        rows_.push_back(std::move(row));
        types_.push_back(node.type);
        return rows_.back();
    };

    // What feeds the first of them, or the features when there are none.
    const auto steps = RecordingStepNodes(nodes, links, of_pin);
    const gui::MLNode* feature = audio.has_feature_node ? NodeOf(nodes, audio.feature_node_id) : nullptr;
    const gui::MLNode* augment = nullptr;
    for (const auto& node : nodes)
        if (node.type == NodeType::AudioAugmentation && !augment && Before(node, nodes, links) && HasReader(node, links)) augment = &node;
    const gui::MLNode* first = !steps.empty() ? steps.front() : augment ? augment : feature;
    const gui::MLNode* source = first ? Before(*first, nodes, links) : nullptr;
    if (source) {
        for (const auto& link : links)
            if (link.to_node == first->id && link.to_pin == first->inputs.front().id) source_pin_ = link.from_pin;
    } else {
        for (const auto& node : nodes)
            if (node.type == NodeType::DataLoader && HasReader(node, links) && !source) source = &node;
        // With their text beside them they can leave by another pin than the first.
        if (source)
            for (const auto& pin : source->outputs)
                if (source_pin_ < 0 && (of_pin ? pin.name == in.pin : gui::SavedPinType(*source, pin.id) == kSoundType)) source_pin_ = pin.id;
    }
    source_ = source ? source->id : -1;

    for (const gui::MLNode* step : steps) {
        AudioPreprocessingConfig read;
        std::string what;
        if (step->type == NodeType::VoiceActivity) {
            what = ReadVoiceActivityNode(*step, read);
            if (what.empty()) what = ActivityWords(*read.voice_activity, in.activity);
        } else {
            what = ReadEvenLevelNode(*step, read);
            if (what.empty())
                what = "Every recording to " + Number(read.level->spec.target_db) + " dB, no sample above " +
                       Number(read.level->spec.peak_db) + " dB";
        }
        Row& row = add(*step, std::move(what), Group::Once);
        row.can_move = row.can_remove = true;
    }
    whole_ = rows_.size();

    batch_features_ = PreparedAudioKindFor(audio.clip_mode, audio) == PreparedAudioKind::Waveform;
    const auto add_feature = [&](Group group) {
        if (!feature) return;
        feature_ = feature->id;
        Row& row = add(*feature, audio_input_view::FeatureFacts(audio), group);
        row.output = std::to_string(AudioFeatureBins(audio)) + " values a frame";
        row.drop = recipe::Drop::Before;
    };
    if (!batch_features_) add_feature(Group::Once);
    // A Pitch of another pin's recordings is a step of theirs.
    const auto reads_these = [&](const gui::MLNode& node) {
        return std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
            return link.to_node == node.id && !node.inputs.empty() && link.to_pin == node.inputs.front().id &&
                   ((link.from_node == source_ && link.from_pin == source_pin_) ||
                    std::any_of(steps.begin(), steps.end(), [&](const gui::MLNode* step) { return step->id == link.from_node; }));
        });
    };
    for (const auto& node : nodes)
        if (node.type == NodeType::Pitch && audio.pitch && (of_pin ? reads_these(node) : Before(node, nodes, links) != nullptr))
            add(node, "The pitch of every frame, for the training targets", Group::Once).drop = recipe::Drop::Before;
    if (augment) {
        Row& row = add(*augment, AudioAugmentationSummary(audio.augmentation), Group::PerBatch);
        if (!row.what.empty() && row.what[0] >= 'a' && row.what[0] <= 'z') row.what[0] = static_cast<char>(row.what[0] - 'a' + 'A');
        if (audio.AugmentsHeldOut()) row.what += ". Validation and Test recordings too, drawn once";
        row.can_remove = true;
        row.drop = recipe::Drop::Before;
    }
    if (batch_features_) add_feature(Group::Last);
    if (config->preprocessing.has_normalization && (!of_pin || config->preprocessing.norm_part == in.pin))
        if (const gui::MLNode* norm = NodeOf(nodes, config->preprocessing.norm_node_id))
            add(*norm, NormalizeWords(config->preprocessing, feature != nullptr), Group::Last).drop = recipe::Drop::Before;

    subtitle_ = (in.dataset.empty() ? std::string("The recordings") : in.dataset) +
                " to the model input. Each step is a node of your graph.";
}

recipe::Steps::Words SoundSteps::GroupWords(Group group) const {
    switch (group) {
        case Group::Once:
            return {"Once, before training", "every recording of every part, kept on disk (cache/audio)",
                    "None: the recordings go on as they are."};
        case Group::PerBatch:
            return {"Each batch, training recordings only", "drawn again every time, never twice the same",
                    "None in this graph: every epoch hears the same recordings."};
        case Group::Last:
            return {"Last", "on the training device with each batch",
                    feature_ >= 0 ? "None: the model reads the features as they are."
                                  : "None: the model reads the sound as it is."};
        case Group::First: break;
    }
    return {};
}

std::string SoundSteps::MoveRefusal(size_t from, long long after) const {
    if (from >= rows_.size() || after >= static_cast<long long>(rows_.size())) return "There is no such step.";
    const auto whole = static_cast<long long>(whole_);
    if (from < whole_) {
        if (after < whole) return {};
        return "'" + rows_[from].name + "' is done once on each whole recording, before a clip is cut from it: it stays before '" +
               rows_[whole_].name + "'.";
    }
    if (types_[from] == NodeType::AudioAugmentation)
        return "'" + rows_[from].name + "' changes the training clips of each batch, before their features are made: a run has "
               "one place for it.";
    if (types_[from] == NodeType::Normalize)
        return "'" + rows_[from].name + "' scales what every other step made: it stays last.";
    return "'" + rows_[from].name + "' is made from the recordings after the steps on them, and scaled after that: it stays "
           "where it is.";
}

std::string SoundSteps::HasOne(NodeType type) const {
    for (size_t i = 0; i < rows_.size(); ++i)
        if (types_[i] == type) return "The graph has one: '" + rows_[i].name + "'. Its settings are in its row";
    return {};
}

std::vector<Addition> SoundSteps::Additions(Group group) const {
    std::vector<Addition> out;
    const auto offer = [&](NodeType type, int after, std::string refusal) {
        Addition step;
        step.type = type;
        step.after = after;
        step.refusal = after < 0 ? "Wire the recordings to the model first, from a Data Loader" : std::move(refusal);
        out.push_back(std::move(step));
        return out.size() - 1;
    };
    if (group == Group::Once) {
        offer(NodeType::VoiceActivity, source_, HasOne(NodeType::VoiceActivity));
        offer(NodeType::EvenLevel, LastOnRecordings(), HasOne(NodeType::EvenLevel));
        for (const NodeType type : {NodeType::MelSpectrogram, NodeType::MFCC, NodeType::Spectrogram, NodeType::KaldiFilterbank,
                                    NodeType::Chroma}) {
            const size_t at = offer(type, LastOnRecordings(), feature_ >= 0 ? HasOne(type) : std::string());
            if (feature_ >= 0 && out[at].refusal.empty())
                out[at].refusal = "The model reads the features of another node already: remove it on the canvas first";
            out[at].heading = "Features";
        }
    } else if (group == Group::PerBatch) {
        offer(NodeType::AudioAugmentation, LastOnRecordings(),
              behind_a_pin_ ? std::string("An Audio Augmentation is not read behind a pin of sounds") : HasOne(NodeType::AudioAugmentation));
    } else if (group == Group::Last) {
        const size_t at = offer(NodeType::Normalize, feature_, HasOne(NodeType::Normalize));
        out[at].parameters = {{"statistics", "per_bin"}};
        if (feature_ < 0) out[at].refusal = "Add a feature node first: Normalize scales its bands";
    }
    return out;
}

std::vector<Addition> SoundSteps::Filters() const {
    if (behind_a_pin_) return {};  // the rows of a table are left out by its own columns, among its steps
    const auto filter = [](const char* label, const char* tip, const std::string& condition, bool dialog = false) {
        Addition step;
        step.label = label;
        step.tip = tip;
        step.name = "Filter";
        step.parameters = {{"condition", condition}};
        step.opens_dialog = dialog;
        return step;
    };
    return {filter("Leave out the quiet ones", "Keeps the recordings at -35 dB or louder",
                   "\"level_db\" >= " + Number(kQuietDb)),
            filter("Leave out those with a long silence", "Keeps the recordings with at most 30 % of silence at their ends",
                   "\"silence\" <= " + Number(kLongSilenceShare)),
            filter("Leave out the very short ones", "Keeps the recordings of 0.2 seconds and more", "\"seconds\" >= 0.2"),
            filter("Leave out the clipped ones", "Keeps the recordings without samples in a row at full scale",
                   "\"clipped\" = 0"),
            filter("Leave out exact copies", "Keeps the first of recordings with the same sound", "\"copy_of\" IS EMPTY"),
            filter("A condition of your own...", "By any column of the recordings' index: a speaker, a label, a length",
                   "\"bytes\" > 0", true)};
}

}  // namespace

bool IsSoundGraph(const std::vector<gui::MLNode>& nodes, const TrainingConfiguration* config) {
    if (config && config->preprocessing_domain == PreprocessingDomain::Audio) return true;
    return !config && std::any_of(nodes.begin(), nodes.end(), [](const gui::MLNode& node) {
        if (node.type != NodeType::DataInput) return false;
        const auto category = node.parameters.find("file_category");
        return category != node.parameters.end() && category->second == "audio";
    });
}

std::shared_ptr<const recipe::Steps> StepsOf(const Input& in) { return std::make_shared<SoundSteps>(in); }

std::vector<const gui::MLNode*> RecordingStepNodes(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                                   const cyxwiz::SoundSteps* of_pin) {
    std::vector<const gui::MLNode*> steps;
    for (const auto& node : nodes) {
        if (!IsRecordingStepNode(node.type)) continue;
        if (of_pin && std::find(of_pin->node_ids.begin(), of_pin->node_ids.end(), node.id) == of_pin->node_ids.end()) continue;
        const gui::MLNode* before = Before(node, nodes, links);
        if (!before || IsRecordingStepNode(before->type)) continue;
        // The first of a chain, then those that read what it leaves.
        const gui::MLNode* at = &node;
        while (at && std::find(steps.begin(), steps.end(), at) == steps.end()) {
            steps.push_back(at);
            const gui::MLNode* next = nullptr;
            for (const auto& other : nodes)
                if (IsRecordingStepNode(other.type) && Before(other, nodes, links) == at) next = &other;
            at = next;
        }
    }
    return steps;
}

AudioPreprocessingConfig ThroughStep(const AudioPreprocessingConfig& config, const std::vector<const gui::MLNode*>& steps,
                                     int node_id) {
    AudioPreprocessingConfig through = config;
    through.voice_activity.reset();
    through.level.reset();
    if (std::none_of(steps.begin(), steps.end(), [node_id](const gui::MLNode* step) { return step->id == node_id; }))
        return through;
    for (const gui::MLNode* step : steps) {
        if (step->type == NodeType::VoiceActivity) through.voice_activity = config.voice_activity;
        else through.level = config.level;
        if (step->id == node_id) break;
    }
    return through;
}

recipe::Proposal ProposalFor(const std::string& check, size_t count, const recipe::Recipe& recipe,
                             const std::vector<gui::MLNode>& nodes) {
    recipe::Proposal proposal;
    const std::string many = CountText(count) + (count == 1 ? " recording " : " recordings ");
    const auto step_of = [&](NodeType type, const char* says) {
        for (const Row& row : recipe.Rows())
            if (const gui::MLNode* step = NodeOf(nodes, row.node_id); step && step->type == type) {
                proposal.present = step->id;
                proposal.present_text = "'" + step->name + "' " + says;
            }
        if (proposal.present >= 0) return;
        for (Addition& addition : recipe.Additions(Group::Once))
            if (addition.type == type) proposal.additions.push_back(std::move(addition));
    };
    const auto filter_of = [&](const std::string& column) {
        for (Addition& addition : recipe.Additions(recipe.FilterGroup())) {
            const auto condition = addition.parameters.find("condition");
            if (condition != addition.parameters.end() && condition->second.starts_with("\"" + column + "\"") &&
                !addition.opens_dialog)
                proposal.additions.push_back(std::move(addition));
        }
    };
    if (check == "quiet") {
        proposal.why = many + (count == 1 ? "is" : "are") + " quiet: below -35 dB.";
        step_of(NodeType::EvenLevel, "is in the graph: it brings every recording to one level.");
        filter_of("level_db");
    } else if (check == "long_silence") {
        proposal.why = many + (count == 1 ? "has" : "have") + " silence in more than 30 % of the length.";
        step_of(NodeType::VoiceActivity, "is in the graph: it takes the silence out.");
        filter_of("silence");
    } else if (check == "clipped") {
        proposal.why = many + (count == 1 ? "is" : "are") + " clipped. What was cut off at full scale cannot be brought back.";
        filter_of("clipped");
    } else if (check == "copy") {
        proposal.why = many + (count == 1 ? "is an exact copy" : "are exact copies") +
                       " of another. A copy can be in Train and in Test, and the result then says too much.";
        filter_of("copy_of");
    } else {
        proposal.why = many + (count == 1 ? "is" : "are") + " not used already: training has nothing to read in them.";
    }
    return proposal;
}

std::string LabelOf(const SoundIndex& index, size_t row) {
    std::string label;
    size_t groups = 0;
    for (const samples::Category& category : index.categories) {
        if (groups == 2) break;
        const int32_t value = row < category.of_row.size() ? category.of_row[row] : -1;
        if (value < 0) continue;
        label += (groups++ ? ", " : "") + category.values[static_cast<size_t>(value)];
    }
    return label.empty() ? std::string(index.File(row)) : label;
}

std::vector<Pick> PicksOf(const SoundIndex& index) {
    std::vector<Pick> picks;
    const auto add = [&](size_t row) {
        if (row < index.Count() && std::none_of(picks.begin(), picks.end(), [row](const Pick& p) { return p.row == row; }))
            picks.push_back({row, LabelOf(index, row)});
    };
    size_t silent = index.Count(), quiet = index.Count(), first = index.Count();
    for (size_t row = 0; row < index.Count(); ++row) {
        if (index.checks[row] & (kSoundUnreadable | kSoundEmpty | kSoundLeftOut)) continue;
        const SoundFacts& facts = index.facts[row];
        if (first == index.Count()) first = row;
        if (facts.rms <= 0.0) continue;  // nothing to hear
        if ((index.checks[row] & kSoundLongSilence) &&
            (silent == index.Count() || facts.SilenceShare() > index.facts[silent].SilenceShare()))
            silent = row;
        if ((index.checks[row] & kSoundQuiet) && (quiet == index.Count() || facts.rms < index.facts[quiet].rms)) quiet = row;
    }
    add(silent);
    add(quiet);
    add(first);
    return picks;
}

std::string LengthAndLevel(double seconds, double rms) {
    char text[64];
    if (rms > 0.0) std::snprintf(text, sizeof(text), "%.2f s, %.1f dB", seconds, 20.0 * std::log10(rms));
    else std::snprintf(text, sizeof(text), "%.2f s, silent", seconds);
    return text;
}

std::string WhyText(const SoundIndex& index, size_t row, const AudioPreprocessingConfig& steps, double kept_seconds) {
    const SoundFacts& facts = index.facts[row];
    std::string text;
    const auto say = [&text](const std::string& sentence) { text += (text.empty() ? "" : " ") + sentence; };
    if (const double softer = index.usual_level_db - facts.LevelDb(); facts.rms > 0.0 && std::isfinite(softer) && softer >= 6.0) {
        char by[32];
        std::snprintf(by, sizeof(by), "%.0f dB", softer);
        say("This one is recorded " + std::string(by) + " below the others.");
        say(steps.level ? "Evened out, the model hears the sound and not the microphone."
                        : "The model hears that too: an Even Out the Level step takes it away.");
    }
    if (facts.SilenceShare() > kLongSilenceShare) {
        char share[32];
        std::snprintf(share, sizeof(share), "%.0f %%", 100.0 * facts.SilenceShare());
        say(std::string(share) + " of this one is silence at its ends.");
        char kept[48];
        std::snprintf(kept, sizeof(kept), "%.2f s", kept_seconds);
        say(steps.voice_activity ? "Without it, " + std::string(kept) + " are left."
                                 : "The model hears that too: a Voice Activity step takes it out.");
    }
    if (text.empty())
        say(steps.voice_activity || steps.level ? "The steps change little here: it was recorded close and at the usual level."
                                                : "No step changes the sound itself: the model hears it as it was recorded.");
    return text;
}

}  // namespace cyxwiz::sound_recipe
