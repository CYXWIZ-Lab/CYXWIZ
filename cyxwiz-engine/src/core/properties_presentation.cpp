#include "properties_presentation.h"

#include "audio_features.h"
#include "audio_input_presentation.h"
#include "audio_manifest.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "noise_removal.h"
#include "parameter_visibility.h"
#include "path_text.h"
#include "prepared_audio_set.h"
#include "rl_graph_compile.h"
#include "rl_graph_presentation.h"
#include "speaker_presentation.h"
#include "../gui/node_editor.h"
#include "../gui/properties_parameter_rules.h"
#include "fitted_state_link.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <numeric>
#include <sstream>

namespace cyxwiz::properties_view {

namespace {

using gui::properties_truth::TruthStatus;

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

std::vector<std::string> Words(const std::string& text) {
    std::vector<std::string> words;
    std::istringstream in(text);
    std::string word;
    while (in >> word) words.push_back(word);
    return words;
}

std::string HumanizeParameterName(const std::string& name) {
    std::string label;
    label.reserve(name.size());
    bool capitalize_next = true;
    for (char ch : name) {
        if (ch == '_' || ch == '-') {
            label.push_back(' ');
            capitalize_next = true;
            continue;
        }
        const auto c = static_cast<unsigned char>(ch);
        label.push_back(capitalize_next ? static_cast<char>(std::toupper(c)) : ch);
        capitalize_next = false;
    }
    return label.empty() ? name : label;
}

// The label under the node's current values (parameter_visibility.h: Gradient
// Boosting's target column is the Time column when it learns a time to event),
// else the registry's, else the parameter's name as words.
std::string ParameterLabel(const gui::MLNode& node, const ParameterDefinition& param) {
    std::string label = ParameterLabelFor(node.type, param.name, node.parameters);
    if (!label.empty()) return label;
    return param.display_name.empty() ? HumanizeParameterName(param.name) : param.display_name;
}

std::string ParamOr(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

std::string WithThousands(size_t value) {
    std::string digits = std::to_string(value);
    std::string out;
    int count = 0;
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        if (count && count % 3 == 0) out.insert(out.begin(), ',');
        out.insert(out.begin(), *it);
        ++count;
    }
    return out;
}

const char* ImplementationName(NodeImplementationStatus status) {
    switch (status) {
        case NodeImplementationStatus::Implemented: return "Implemented";
        case NodeImplementationStatus::Template: return "Planned";
        case NodeImplementationStatus::Deprecated: return "Deprecated";
        case NodeImplementationStatus::External: return "External";
    }
    return "Unknown";
}

ChipKind ImplementationKind(NodeImplementationStatus status) {
    switch (status) {
        case NodeImplementationStatus::Implemented: return ChipKind::Ok;
        case NodeImplementationStatus::Template: return ChipKind::Planned;
        case NodeImplementationStatus::Deprecated: return ChipKind::Deprecated;
        case NodeImplementationStatus::External: return ChipKind::External;
    }
    return ChipKind::Info;
}

Truth TruthFrom(const gui::properties_truth::PropertyTruth& property) {
    Truth t;
    t.canonical_key = property.canonical_key;
    if (!property.canonical_key.empty()) t.keys.push_back(property.canonical_key);
    if (!property.source_key.empty() && property.source_key != property.canonical_key)
        t.keys.push_back(property.source_key);
    for (const auto& alias : property.aliases_present) {
        if (std::find(t.keys.begin(), t.keys.end(), alias.key) == t.keys.end()) t.keys.push_back(alias.key);
        t.aliases.emplace_back(alias.key, alias.value);
    }
    t.label = property.label;
    t.value = property.effective_value;
    t.default_value = property.default_value;
    t.source_key = property.source_key;
    t.owner = gui::properties_truth::TruthOwnerName(property.owner);
    t.message = property.message;
    t.quick_editable = property.quick_editable;
    t.requires_dialog = property.requires_dialog;
    for (const auto status : property.statuses) t.chips.push_back(ChipFor(status));
    t.provenance = "Source: " + (property.source_key.empty() ? std::string("(none)") : property.source_key) +
                   " \xC2\xB7 Owner: " + t.owner;
    return t;
}

// Which of an Audio Augmentation's settings its wires leave without a use: the
// Recorded noise ones with nothing on the Noise pin, the Room ones with
// nothing on the Rooms pin (Rooms itself stays), and a made room's while the
// rooms are recorded.
bool MootInAugmentation(const Inputs& in, const gui::MLNode& node, const std::string& key) {
    const auto wired = [&](const char* pin) {
        return !in.nodes || !in.links || RecordingsInputOf(node, pin, *in.nodes, *in.links) != nullptr;
    };
    const bool made = ParamOr(node, "rooms") == "made";
    if (key.rfind("recorded_", 0) == 0) return !wired(kNoisePin);
    if (key == "room_probability") return !made && !wired(kRoomsPin);
    if (key.rfind("echo_", 0) == 0 || key.rfind("direct_", 0) == 0) return !made;
    return false;
}

// A setting another node of the graph makes moot: a Policy Head's starting log
// std when it feeds SAC, whose log std comes from the state, or TD3, which has
// none (TOFIX216); and a Data Split's Stratified when the Data Input has a
// column whose rows stay together, where Compile keeps them so
bool MootInGraph(const Inputs& in, const gui::MLNode& node, const ParameterDefinition& param) {
    if (node.type == gui::NodeType::DataSplit && param.name == "stratified") {
        const TrainingConfiguration* run = in.compiled ? in.compiled->config : nullptr;
        return run && run->data_split_node_id == node.id && !run->dataset_roles.policy.group_column.empty();
    }
    // A linked State wins over a state file (TOFIX253): the file hides.
    if (param.name == "state_path" && in.links && IsFitCapableNode(node.type))
        return StateInputLinked(node, *in.links);
    if (node.type == gui::NodeType::AudioAugmentation) return MootInAugmentation(in, node, param.name);
    if (node.type != gui::NodeType::PolicyHead || param.name != "log_std_init" || !in.nodes || !in.links) return false;
    return std::any_of(in.links->begin(), in.links->end(), [&](const gui::NodeLink& l) {
        return l.from_node == node.id && std::any_of(in.nodes->begin(), in.nodes->end(), [&](const gui::MLNode& n) {
                   return n.id == l.to_node && (n.type == gui::NodeType::SAC || n.type == gui::NodeType::TD3);
               });
    });
}

SettingGroup* GroupNamed(View& view, const char* name) {
    const auto it = std::find_if(view.groups.begin(), view.groups.end(),
                                 [name](const SettingGroup& g) { return g.name == name; });
    return it == view.groups.end() ? nullptr : &*it;
}

// A feature node says under its extra values how many the model reads.
void AddFeatureNotes(const gui::MLNode& node, View& view) {
    SettingGroup* extra = IsAudioFeatureNode(node.type) ? GroupNamed(view, "Extra values per frame") : nullptr;
    AudioPreprocessingConfig feature;
    if (!extra || !ReadAudioFeatureNode(node, feature).empty()) return;  // the settings say what is wrong
    extra->notes.push_back({audio_input_view::FrameValuesLine(feature), GroupNote::Tone::Fact, extra->rows.size()});
}

// What an Audio Augmentation's Noise and Rooms pins read, or why their steps
// are off, over the groups' settings.
void AddAugmentationNotes(const Inputs& in, const gui::MLNode& node, View& view) {
    if (node.type != gui::NodeType::AudioAugmentation || !in.nodes || !in.links) return;
    // "Reads 120 noise recordings from Noise recordings."
    const auto reads = [&](const gui::MLNode& from, const std::string& kind) -> GroupNote {
        const auto clips = GraphAudioClipsOf(DatasetNameFromNode(from));
        if (!clips || !clips->manifest)
            return {from.name + " is not loaded: open it and select Apply.", GroupNote::Tone::Warning, 0};
        const size_t count = clips->manifest->UsableRows().size();
        return {"Reads " + WithThousands(count) + " " + kind + (count == 1 ? " recording" : " recordings") + " from " +
                    from.name + ".",
                GroupNote::Tone::Muted, 0};
    };
    const gui::MLNode* noise = RecordingsInputOf(node, kNoisePin, *in.nodes, *in.links);
    if (SettingGroup* group = GroupNamed(view, "Recorded noise"); group && noise) {
        group->notes.push_back(reads(*noise, "noise"));
    } else if (!group) {
        // Every setting of the group is moot: its place says why.
        SettingGroup off{"Recorded noise", false, {}, {}};
        off.notes.push_back({"Off: nothing is connected to the Noise pin. Connect a Data Input with a folder of noise "
                             "recordings to use it.",
                             GroupNote::Tone::Warning, 0});
        const auto after = std::find_if(view.groups.begin(), view.groups.end(),
                                        [](const SettingGroup& g) { return g.name == "Gaussian noise"; });
        view.groups.insert(after == view.groups.end() ? after : after + 1, std::move(off));
    }
    SettingGroup* room = GroupNamed(view, "Room");
    if (!room || ParamOr(node, "rooms") == "made") return;
    const gui::MLNode* rooms = RecordingsInputOf(node, kRoomsPin, *in.nodes, *in.links);
    GroupNote note = rooms ? reads(*rooms, "room")
                           : GroupNote{"Off: nothing is connected to the Rooms pin. Connect a Data Input with room "
                                       "recordings, or choose Made by the Engine.",
                                       GroupNote::Tone::Warning, 0};
    note.before_row = 1;  // under Rooms
    room->notes.push_back(std::move(note));
}

// Under an Audio Augmentation's Applies to: what Validation and Test hear.
void AddAugmentationPartsNote(const gui::MLNode& node, View& view) {
    SettingGroup* clips = node.type == gui::NodeType::AudioAugmentation ? GroupNamed(view, "Clips") : nullptr;
    if (!clips) return;
    clips->notes.push_back({ParamOr(node, kAppliesToParameter) == kAudioAppliesToWords[1]
                                ? "A Validation or Test clip gets the same noise, room and level every time, so one "
                                  "epoch can be compared with the next and one model with another."
                                : "Validation and Test clips stay as recorded. This is right for a model that only has "
                                  "to understand noisy sound.",
                            GroupNote::Tone::Muted, clips->rows.size()});
}

// Under an Apply Mask's Kind: the values a frame its mask holds, from the
// Spectrogram the mask was made from.
void AddMaskKindNote(const Inputs& in, const gui::MLNode& node, View& view) {
    SettingGroup* mask = node.type == gui::NodeType::ApplyMask ? GroupNamed(view, "Mask") : nullptr;
    if (!mask || !in.nodes || !in.links) return;
    ApplyMaskSettings settings;
    if (!ReadApplyMask(node.parameters, settings).empty()) return;  // the settings say what is wrong
    const gui::MLNode* feature = MaskFeatureNodeOf(node, *in.nodes, *in.links);
    AudioPreprocessingConfig read;
    if (!feature || !ReadAudioFeatureNode(*feature, read).empty()) {
        mask->notes.push_back({"The mask is made from a Spectrogram: wire the Mask pin from the last layer after one.",
                               GroupNote::Tone::Muted, mask->rows.size()});
        return;
    }
    settings.frames = read.spec;
    mask->notes.push_back({MaskKindNote(settings), GroupNote::Tone::Muted, mask->rows.size()});
}

// A Multi-Resolution STFT Loss's three resolutions, each under its own name,
// and the FFT sizes they come to at the recordings' rate.
void AddStftResolutionNotes(const Inputs& in, const gui::MLNode& node, View& view) {
    SettingGroup* group =
        node.type == gui::NodeType::MultiResolutionStftLoss ? GroupNamed(view, "Resolutions") : nullptr;
    if (!group) return;
    StftLossSettings settings;
    const bool usable = ReadStftLoss(node.parameters, settings).empty();
    for (const StftLossSettings::Resolution& resolution : settings.resolutions)
        for (size_t i = 0; i < group->rows.size(); ++i) {
            Setting& row = group->rows[i];
            if (row.key == resolution.window) {
                group->notes.push_back({resolution.name, GroupNote::Tone::Fact, i});
                row.label = "Window (ms)";
            } else if (row.key == resolution.hop) {
                row.label = "Hop (ms)";
            }
        }
    const gui::MLNode* source =
        in.nodes && in.links ? gui::DataInputUpstreamOf(node, *in.nodes, *in.links) : nullptr;
    const auto clips = source ? GraphAudioClipsOf(DatasetNameFromNode(*source)) : std::nullopt;
    if (usable)
        group->notes.push_back({StftLossRateNote(settings, clips ? clips->sample_rate : 0), GroupNote::Tone::Muted,
                                group->rows.size()});
}

// What a Voice Activity left of its recordings, once this session prepared or
// opened a set with its settings; nothing before that.
void AddVoiceActivityResult(const Inputs& in, const gui::MLNode& node, View& view) {
    if (node.type != gui::NodeType::VoiceActivity || !in.nodes || !in.links) return;
    AudioPreprocessingConfig read;
    if (!ReadVoiceActivityNode(node, read).empty()) return;  // the settings say what is wrong
    const gui::MLNode* source = gui::DataInputUpstreamOf(node, *in.nodes, *in.links);
    const auto clips = source ? GraphAudioClipsOf(DatasetNameFromNode(*source)) : std::nullopt;
    if (!clips || !clips->manifest) return;
    const auto kept = KnownVoiceActivity(clips->manifest->fingerprint, clips->sample_rate, *read.voice_activity);
    if (!kept) return;
    SettingGroup result{"Result", false, {}, {}};
    result.notes.push_back({VoiceActivityKeptText(*kept), GroupNote::Tone::Fact, 0});
    if (std::string whole = VoiceActivityKeptWholeText(*kept); !whole.empty())
        result.notes.push_back({std::move(whole), GroupNote::Tone::Muted, 0});
    view.groups.push_back(std::move(result));
}

// A learner (PPO, SAC, TD3, DQN) says under its Checkpoints settings what they
// take on disk, once the graph compiles (the networks' and the replay
// buffer's sizes come from the compile).
void AddRunDiskNote(const Inputs& in, const gui::MLNode& node, View& view) {
    if (!IsRLLearnerNode(node.type) || !in.compiled || !in.compiled->config || !in.compiled->config->rl) return;
    const RLTrainingConfiguration& rl = *in.compiled->config->rl;
    SettingGroup* group = GroupNamed(view, "Checkpoints");
    if (rl.learner_node_id != node.id || !group) return;
    group->notes.push_back(
        {rl_graph::RunDiskText(rl_graph::RunDiskFor(rl)), GroupNote::Tone::Muted, group->rows.size()});
}

// The lines under the settings of the Data Split, Cosine Dense, Angular
// Margin Loss and Pair Metrics (speaker_presentation.h), each under its row.
void AddSpeakerNotes(const Inputs& in, const gui::MLNode& node, View& view) {
    for (auto& note : speaker_view::SettingsNotes(node, in.compiled ? in.compiled->config : nullptr)) {
        for (SettingGroup& group : view.groups) {
            const auto row = std::find_if(group.rows.begin(), group.rows.end(),
                                          [&note](const Setting& setting) { return setting.key == note.after; });
            if (row == group.rows.end()) continue;
            group.notes.push_back({std::move(note.text), GroupNote::Tone::Muted,
                                   static_cast<size_t>(row - group.rows.begin()) + 1});
            break;
        }
    }
}

}  // namespace

const char* ChipKindName(ChipKind kind) {
    switch (kind) {
        case ChipKind::Ok: return "ok";
        case ChipKind::Dialog: return "dialog";
        case ChipKind::Default: return "default";
        case ChipKind::Alias: return "alias";
        case ChipKind::Missing: return "missing";
        case ChipKind::Conflict: return "conflict";
        case ChipKind::Stale: return "stale";
        case ChipKind::Unsupported: return "unsupported";
        case ChipKind::Info: return "info";
        case ChipKind::Planned: return "planned";
        case ChipKind::Deprecated: return "deprecated";
        case ChipKind::External: return "external";
    }
    return "info";
}

Chip ChipFor(TruthStatus status) {
    switch (status) {
        case TruthStatus::OK: return {ChipKind::Ok, "OK"};
        case TruthStatus::Missing: return {ChipKind::Missing, "missing"};
        case TruthStatus::Defaulted: return {ChipKind::Default, "default"};
        case TruthStatus::AliasUsed: return {ChipKind::Alias, "alias"};
        case TruthStatus::Stale: return {ChipKind::Stale, "stale"};
        case TruthStatus::Conflicting: return {ChipKind::Conflict, "conflict"};
        case TruthStatus::RuntimeOnly: return {ChipKind::Info, "runtime"};
        case TruthStatus::CompilerOnly: return {ChipKind::Info, "compiler"};
        case TruthStatus::Unsupported: return {ChipKind::Unsupported, "unsupported"};
        case TruthStatus::RequiresDialog: return {ChipKind::Dialog, "dialog"};
    }
    return {ChipKind::Info, gui::properties_truth::TruthStatusName(status)};
}

const Truth* FindTruth(const std::vector<Truth>& truths, const std::string& key) {
    if (key.empty()) return nullptr;
    for (const auto& truth : truths) {
        if (std::find(truth.keys.begin(), truth.keys.end(), key) != truth.keys.end()) return &truth;
    }
    return nullptr;
}

std::string ShortLabel(const std::string& label, const std::string& group) {
    if (group.empty()) return label;
    const auto label_words = Words(label);
    const auto group_words = Words(group);
    size_t strip = 0;
    while (strip < group_words.size() && strip + 1 < label_words.size()) {
        const std::string a = Lower(label_words[strip]);
        const std::string b = Lower(group_words[strip]);
        // "Preview" matches "previews": one is a prefix of the other.
        if (a.rfind(b, 0) != 0 && b.rfind(a, 0) != 0) break;
        ++strip;
    }
    if (strip == 0) return label;
    std::string out;
    for (size_t i = strip; i < label_words.size(); ++i) {
        if (!out.empty()) out.push_back(' ');
        out += label_words[i];
    }
    if (!out.empty()) out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
    return out;
}

namespace {

// A Data Loader: its pins, what each setting comes to for the data that
// reaches it, and the parts of its long list of advanced settings.
void AddLoader(const Inputs& in, const gui::MLNode& node, View& view) {
    static const loader_view::Facts nothing;
    const loader_view::Facts& data = in.loader_data ? *in.loader_data : nothing;
    const loader_view::Settings settings(node.parameters);
    for (SettingGroup& group : view.groups) {
        // How a run ends is one choice over two settings: one row, by the first.
        std::erase_if(group.rows, [](const Setting& row) { return row.key == loader_keys::kStopAfterMinutes; });
        for (Setting& row : group.rows) {
            loader_view::Meaning meaning = loader_view::MeaningOf(row.key, settings, data);
            row.meaningless = std::move(meaning.reason);
            row.locked = meaning.locked;
            if (group.advanced) row.part = row.param->group;
            if (row.key == loader_keys::kWeightColumn) row.columns = data.number_columns;
            if (row.key == loader_keys::kStopAfterSteps) {
                row.label = row.full_label = "Stop after";
                row.differs_from_default = false;  // All epochs, in the same row, is the way back
            }
        }
    }
    if (!in.nodes || !in.links) return;

    if (std::string problem = loader_view::Conflict(settings); !problem.empty()) {
        view.settings_note = std::move(problem);
        view.settings_note_warns = true;
    } else if (gui::IsDatasetContractDataLoader(node)) {
        view.settings_note = loader_view::kPinsNote;
    }
    if (!gui::IsDatasetContractDataLoader(node)) return;
    LoaderPins& pins = view.loader_pins.emplace();
    pins.node = loader_view::PinsOf(node, data);
    std::vector<int> outputs(pins.node.pins.size());
    std::iota(outputs.begin(), outputs.end(), 0);
    pins.view = loader_view::BuildPins(pins.node.pins, outputs, node, *in.nodes, *in.links, data, settings.Int("batch_size"));
}

}  // namespace

RawRow MakeRawRow(std::string key, const std::string& value) {
    constexpr size_t kShownChars = 80;
    RawRow row;
    row.key = std::move(key);
    const size_t lines = value.empty() ? 0 : 1 + static_cast<size_t>(std::count(value.begin(), value.end(), '\n'));
    if (lines <= 1 && value.size() <= kShownChars) {
        row.value = value;
        return row;
    }
    std::string first;
    size_t start = 0;
    while (start < value.size()) {
        const size_t end = value.find('\n', start);
        std::string line = value.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") != std::string::npos) {
            first = std::move(line);
            break;
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    if (first.size() > kShownChars) first = first.substr(0, kShownChars);
    row.value = first + "...";
    row.value_note = lines > 1 ? std::to_string(lines) + " lines, " + std::to_string(value.size()) + " characters"
                               : std::to_string(value.size()) + " characters";
    row.value_full = value;
    return row;
}

View Build(const Inputs& in) {
    View v;
    if (!in.node) return v;
    const gui::MLNode& node = *in.node;

    // Header
    v.header.name = node.name;
    v.header.id = node.id;
    if (in.metadata) {
        v.header.icon = in.metadata->icon;
        v.header.type_name = in.metadata->name;
        v.header.category = GetCategoryDisplayName(in.metadata->category);
        v.header.implementation = ImplementationName(in.metadata->status);
        v.header.implementation_kind = ImplementationKind(in.metadata->status);
        v.header.badge = in.metadata->badge;
    }
    if (node.type == gui::NodeType::Plot || node.type == gui::NodeType::Dashboard) {
        v.header.primary_label = node.type == gui::NodeType::Plot ? "Open Plot window" : "Open Dashboard";
        v.header.primary_tip = "Pick the plot type, columns, rows and colours";
        v.header.primary_tip_detail = "(reads the data at this node)";
    } else if (in.has_dialog) {
        v.header.primary_label = "Open Dialog...";
        v.header.primary_tip = "Open detailed configuration dialog";
        v.header.primary_tip_detail = "(Configure all settings with preview)";
    }

    if (node.type == gui::NodeType::MelToAudio && in.compiled && in.compiled->config) {
        for (const CompiledMelToAudio& compiled : in.compiled->config->mel_to_audio) {
            if (compiled.node_id != node.id) continue;
            v.header.state_ok = compiled.problem.empty();
            v.header.state = v.header.state_ok ? "Ready for Speak" : "Needs a fix";
        }
    }

    // Truths
    for (const auto& property : in.truth.properties) v.truths.push_back(TruthFrom(property));

    // Route and rows
    if (in.dialog_only) {
        v.route = SettingsRoute::DialogOnly;
    } else if (in.custom_editor) {
        v.route = SettingsRoute::Custom;
    } else if (node.type == gui::NodeType::Plot || node.type == gui::NodeType::Dashboard) {
        v.route = SettingsRoute::ViewSettings;
    } else if (!in.metadata || in.metadata->parameters.empty()) {
        v.route = SettingsRoute::Fallback;
    } else {
        v.route = SettingsRoute::Metadata;
        auto group_for = [&v](const std::string& name, bool advanced) -> SettingGroup& {
            for (auto& g : v.groups) {
                if (g.name == name && g.advanced == advanced) return g;
            }
            v.groups.push_back(SettingGroup{name, advanced, {}, {}});
            return v.groups.back();
        };
        for (const auto& param : in.metadata->parameters) {
            if (gui::properties_rules::ShouldHideGenericParameter(node, param) || MootInGraph(in, node, param)) continue;
            Setting row;
            row.param = &param;
            row.key = param.name;
            const std::string group_name = param.advanced ? "Advanced settings" : param.group;
            row.full_label = ParameterLabel(node, param);
            row.label = ShortLabel(row.full_label, group_name);
            const auto it = node.parameters.find(param.name);
            row.stored = it != node.parameters.end() && !it->second.empty();
            row.value = row.stored ? it->second : !param.absent_value.empty() ? param.absent_value : param.default_value;
            row.required = param.required;
            row.differs_from_default = !param.default_value.empty() && row.value != param.default_value;
            std::string error;
            if (!gui::properties_rules::ValidateParameter(row.value, param, error)) row.validation_error = error;
            group_for(group_name, param.advanced).rows.push_back(std::move(row));
        }
        // Advanced after the named groups, named groups after the flat one.
        std::stable_sort(v.groups.begin(), v.groups.end(), [](const SettingGroup& a, const SettingGroup& b) {
            if (a.advanced != b.advanced) return !a.advanced;
            return a.name.empty() && !b.name.empty();
        });
        AddFeatureNotes(node, v);
        AddAugmentationNotes(in, node, v);
        AddVoiceActivityResult(in, node, v);
        AddAugmentationPartsNote(node, v);
        AddMaskKindNote(in, node, v);
        AddStftResolutionNotes(in, node, v);
        AddSpeakerNotes(in, node, v);
        AddRunDiskNote(in, node, v);
        // Every setting hidden: the dialog has them, when the node has one (a
        // Policy Head under SAC keeps none and has none)
        if (v.groups.empty() && in.has_dialog) v.settings_note = "Configure this node from its dialog.";
        if (node.type == gui::NodeType::MelToAudio)
            v.settings_note = "Speak starts from these. Changing them never needs training again.";
    }

    // The steps inside a composite layer, sized from the node's compiled input.
    {
        std::vector<size_t> input_sample;
        if (in.compiled && in.compiled->config) {
            for (const auto& layer : in.compiled->config->layers) {
                if (layer.node_id == node.id) input_sample = layer.input_shape;
            }
        }
        v.inside = BuildLayerInside(node.type, node.parameters, input_sample);
    }

    // Attach truths to rows; the rest is listed read-only.
    std::vector<const Truth*> matched;
    for (auto& group : v.groups) {
        for (auto& row : group.rows) {
            row.truth = FindTruth(v.truths, row.key);
            if (row.truth) matched.push_back(row.truth);
        }
    }
    for (const auto& truth : v.truths) {
        if (std::find(matched.begin(), matched.end(), &truth) == matched.end()) v.loose_truths.push_back(&truth);
    }
    // Data Input: the data fact (A7-4)
    if (node.type == gui::NodeType::DataInput) {
        DataFact fact;
        // A file, the folder of an image / audio Data Input, or a CyxCloud file.
        std::string file = ParamOr(node, "file_path");
        if (file.empty()) file = ParamOr(node, "folder_path");
        const bool cloud = ParamOr(node, "source_type") == "cloud";
        if (cloud) file = ParamOr(node, "cloud_file_name");
        if (cloud && !file.empty()) {
            fact.label = file;  // others may have written it: text, no path of this computer
        } else if (!file.empty()) {
            const std::filesystem::path path = PathFromText(file);
            fact.label = PathText((path.has_filename() ? path : path.parent_path()).filename());
        } else if (in.dataset && !in.dataset->dataset_name.empty()) {
            fact.label = in.dataset->dataset_name;
        } else {
            fact.label = "No file chosen";
        }
        if (in.dataset && in.dataset->found) {
            fact.loaded = true;
            fact.store = in.dataset->backing_store;
            std::string detail;
            if (in.dataset->rows > 0) {
                detail = WithThousands(in.dataset->rows) +
                         (in.dataset->backing_store == "ImageDataset" ? " images" : " rows");
            }
            if (!in.dataset->columns.empty()) {
                if (!detail.empty()) detail += " \xC3\x97 ";
                detail += std::to_string(in.dataset->columns.size()) + " columns";
            }
            if (in.dataset->has_class_count && in.dataset->class_count > 0) {
                if (!detail.empty()) detail += ", ";
                detail += std::to_string(in.dataset->class_count) + " classes";
            }
            fact.detail = detail;
        } else {
            fact.loaded = false;
            fact.note = file.empty() ? "Open the dialog to choose the data."
                        : !cloud     ? "Not loaded: press Apply in the dialog to read it."
                        : ParamOr(node, "dataset_name").empty()
                            ? "In CyxCloud, and not applied yet: press Apply in the dialog to finish."
                            : "In CyxCloud: a server node reads it from there.";
        }
        v.data = std::move(fact);
    }

    if (v.route == SettingsRoute::DialogOnly) {
        v.settings_note = v.loose_truths.empty() && !v.data
                              ? "This node is set up in its dialog."
                              : "Everything else about this node is set in its dialog.";
    }
    if (node.type == gui::NodeType::DataLoader) AddLoader(in, node, v);

    // Cards
    if (in.compiled && in.nodes && in.links) {
        v.has_compiled = true;
        v.compiled = BuildCompiledNodeCard(*in.nodes, *in.links, node.id, *in.compiled);
    }
    if (node.type == gui::NodeType::Concatenate && in.nodes && in.links) {
        v.fusion = BuildSequenceFusionCard(*in.nodes, *in.links, node.id);
    }

    // Advanced
    v.has_position = node.has_initial_position;
    v.position_x = node.initial_pos_x;
    v.position_y = node.initial_pos_y;
    if (in.links) {
        for (const auto& link : *in.links) {
            if (link.to_node == node.id) ++v.links_in;
            if (link.from_node == node.id) ++v.links_out;
        }
    }
    for (const auto& raw : in.truth.raw_parameters) {
        RawRow row = MakeRawRow(raw.key, raw.value);
        row.maps_to = raw.maps_to;
        row.cleanup_allowed = raw.cleanup_allowed;
        row.cleanup_reason = raw.cleanup_reason;
        for (const auto status : raw.statuses) row.chips.push_back(ChipFor(status));
        v.raw.push_back(std::move(row));
    }
    for (const auto& [key, value] : node.parameters) {
        const bool listed = std::any_of(v.raw.begin(), v.raw.end(), [&key](const RawRow& r) { return r.key == key; });
        if (!listed) v.raw.push_back(MakeRawRow(key, value));
    }
    return v;
}

EmptyView BuildEmpty(const std::string& file_path,
                     size_t node_count,
                     size_t link_count,
                     LiveCompileState state,
                     const TrainingConfiguration* config,
                     const std::vector<gui::MLNode>* nodes,
                     bool data_pipeline) {
    EmptyView e;
    e.graph_name = file_path.empty() ? "Untitled graph" : std::filesystem::path(file_path).stem().string();
    e.nodes = node_count;
    e.links = link_count;
    if (data_pipeline) {
        e.status = node_count ? "Not compiled for training" : "";
        e.kind = CompiledStatusKind::None;
        return e;
    }
    switch (state) {
        case LiveCompileState::NotCompiled:
            e.status = node_count ? "Not compiled yet" : "";
            e.kind = CompiledStatusKind::None;
            break;
        case LiveCompileState::Compiling:
            e.status = "Compiling...";
            e.kind = CompiledStatusKind::Pending;
            break;
        case LiveCompileState::Compiled:
            e.status = "Compiled";
            e.kind = CompiledStatusKind::Ok;
            break;
        case LiveCompileState::Failed:
            e.status = "Compile failed";
            e.kind = CompiledStatusKind::Failed;
            break;
    }
    if (config) {
        size_t errors = 0;
        std::string first_node;
        for (const auto& issue : config->issues) {
            if (issue.level != IssueLevel::Error) continue;
            ++errors;
            if (first_node.empty() && nodes) {
                for (const auto& n : *nodes) {
                    if (n.id == issue.node_id) {
                        first_node = n.name;
                        break;
                    }
                }
            }
        }
        if (errors > 0) {
            e.first_error = std::to_string(errors) + (errors == 1 ? " error" : " errors");
            if (!first_node.empty()) e.first_error += " on " + first_node;
        }
    }
    return e;
}

bool NameFieldStale(const NameField& field, const gui::MLNode& node) {
    return field.node_id != node.id || field.copied != node.name;
}

}  // namespace cyxwiz::properties_view
