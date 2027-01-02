#include "graph_run_identity.h"

#include "data_input_parameters.h"
#include "loader_settings.h"
#include "sha256_digest.h"
#include "training_parameter_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <set>

namespace cyxwiz {
namespace {

// The Data Loader's settings that do not change what a run computes, or that
// the plan check compares by name.
bool IsRunControl(const std::string& key) {
    static const std::set<std::string> kKeys = {
        "epochs", "batch_size", training_contract::kGradientAccumulationStepsKey, "validation_freq",
        "early_stopping_patience", "log_interval", "num_workers", "prefetch_factor", "pin_memory",
        "save_best_checkpoint", "checkpoint_dir", "keep_resume_checkpoints", "resume_checkpoint_every_minutes",
        "initialize_from_checkpoint", "initialize_from_weights_file", loader_keys::kValidationBatchSize,
        loader_keys::kStopAfterSteps, loader_keys::kStopAfterMinutes};
    return kKeys.count(key) > 0 || key.rfind("generation_preview", 0) == 0;
}

// A Data Loader setting that says which rows make a batch, at the value its
// absence means, or one no other setting asks for (a share without Rows to
// use: share): a graph saved before the setting existed is the same graph.
bool IsIdleLoaderSetting(const gui::MLNode& node, const std::string& key) {
    static const std::set<std::string> kKeys = {
        loader_keys::kRowsToUse,    loader_keys::kRowsShare,   loader_keys::kSimilarLengths,
        loader_keys::kWeightColumn, loader_keys::kRowsPerClass, loader_keys::kViewsPerRow,
        loader_keys::kBatchBy,      loader_keys::kBatchLength, loader_keys::kBatchesPerEpoch};
    if (kKeys.count(key) == 0) return false;
    std::string error;
    const LoaderSettings settings = ReadLoaderSettings(node.parameters, error);
    if (!error.empty()) return false;
    if (key == loader_keys::kRowsShare && settings.rows != LoaderSettings::Rows::Share) return true;
    if (key == loader_keys::kBatchLength && settings.batch_by != LoaderSettings::CountBy::Length) return true;
    auto without = node.parameters;
    without.erase(key);
    return ReadLoaderSettings(without, error) == settings;
}

// What a node records about the data it has loaded in this session (the
// Data Input's dialog writes it on Apply): not a setting, and absent until
// the data is loaded.
bool IsLoadState(const std::string& key) {
    static const std::set<std::string> kKeys = {"configured", "data_loaded", "memory_bytes"};
    return kKeys.count(key) > 0 || key.rfind('_', 0) == 0 || key.rfind("loaded_", 0) == 0 ||
           key.rfind("audit_", 0) == 0;
}

// Which data boundary a Data Input, Data Split or Data Loader uses: the
// Engine writes it when it opens a graph (RebuildDataBoundaryPins), and the
// pins it gives are in the links.
bool IsBoundaryContract(const gui::MLNode& node, const std::string& key) {
    const bool data_node = node.type == gui::NodeType::DataInput || node.type == gui::NodeType::DataSplit ||
                           node.type == gui::NodeType::DataLoader;
    return data_node && (key == "data_boundary_pin_contract" || key == "data_boundary_migration_required");
}

// A Data Input setting at the value its absence means: a graph saved before
// the setting existed, or before its Data Input was applied, is the same graph
// (the audio clip mode, TOFIX251 251.7; no group column, 251.11; durations
// in Mel frames, 251.16b; the rest of
// the settings Apply writes are TOFIX251 F24). The CSV reader's settings are
// here only where the dialog's default is the reader's.
bool IsAbsentDefault(const std::string& key, const std::string& value) {
    static const std::map<std::string, std::set<std::string>> kDefaults = {
        {"audio_clip_mode", {"head"}},  {"audio_group_col", {""}},  {"audio_layout", {"0"}},
        {"audio_durations_unit", {"mel_frames"}}, {"audio_durations_hop", {""}}, {"audio_durations_rate", {""}},
        {"audio_labels_csv", {""}},     {"audio_filename_col", {""}}, {"audio_label_col", {""}},
        {"selected_columns", {"", "[]"}}, {"force_disk_backed", {"false"}}, {"folder_path", {""}},
        {"archive_member", {""}},       {"json_path", {""}},          {"label_column", {""}},
        {"source_type", {"file"}},      {"skip_rows", {"0"}},         {"max_rows", {"0"}},
        {"decimal_point", {"."}},       {"column_types", {""}},       {"column_reading", {""}},
        {"group_column", {""}}};
    const auto it = kDefaults.find(key);
    return it != kDefaults.end() && it->second.count(value) > 0;
}

std::string Parameter(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

// A Data Input setting its data is not read by: Apply keeps only the
// settings of the node's kind of data (it drops another kind's, such as a
// text column on a table), and a JSON or Parquet file has no header,
// delimiter or rows to skip. A .jsonl file reads as JSON Lines whatever
// json_lines says (the executor and the dialog's loader both).
bool IsUnreadDataInputSetting(const gui::MLNode& node, const std::string& key) {
    static const std::set<std::string> kText = {"text_layout", "text_column", "text_label_column"};
    static const std::set<std::string> kImage = {"image_layout", "labels_csv"};
    static const std::set<std::string> kAudio = {"audio_layout",    "audio_labels_csv", "audio_filename_col",
                                                 "audio_label_col", "audio_group_col",  "sample_rate",
                                                 "max_duration",    "audio_clip_mode"};
    static const std::set<std::string> kCsvReader = {"has_header",           "delimiter", "decimal_point", "quote_char",
                                                     "missing_value_tokens", "skip_rows", "max_rows"};
    const std::string category = Parameter(node, "file_category");
    const bool tabular = category == "tabular" || category == "timeseries";
    if (tabular || category == "image" || category == "audio" || category == "text") {
        if (category != "text" && kText.count(key) > 0) return true;
        if (category != "image" && kImage.count(key) > 0) return true;
        if (category != "audio" && kAudio.count(key) > 0) return true;
    }
    const std::string file_type = Parameter(node, "file_type");
    if ((file_type == "json" || file_type == "parquet") && kCsvReader.count(key) > 0) return true;
    if (key == "json_lines" && std::filesystem::path(Parameter(node, "file_path")).extension() == ".jsonl") return true;
    return false;
}

// Which rule a fingerprint is made by. Today's (kByPlace) names a link's pin
// by its place among its node's inputs or outputs: a pin's id is a number
// counted through the whole graph, so a node type that gained an input
// (Audio Augmentation's Noise and Rooms) moved every id after it, and a graph
// nobody changed was another one. Checkpoints saved before 2026-12-25 counted
// the ids (kAfterApply), and before 2026-12 also the Data Input settings Apply
// writes or drops (kBeforeApply), so a graph opened from its file and the same
// graph after its data loaded were two graphs.
enum class FingerprintRule { kByPlace, kAfterApply, kBeforeApply };

bool CountsInFingerprint(const gui::MLNode& node, const std::string& key, const std::string& value,
                         FingerprintRule rule) {
    if (IsLoadState(key) || (node.type == gui::NodeType::DataLoader && IsRunControl(key))) return false;
    // Where a file was downloaded from; the file itself is in the run's dataset manifest
    if (node.type == gui::NodeType::DataInput && data_input_origin::IsKey(key)) return false;
    if (rule == FingerprintRule::kBeforeApply) {
        return !(node.type == gui::NodeType::DataInput &&
                 ((key == "audio_clip_mode" && value == "head") || (key == "audio_group_col" && value.empty())));
    }
    if (IsBoundaryContract(node, key)) return false;
    if (node.type == gui::NodeType::DataLoader) return !IsIdleLoaderSetting(node, key);
    if (node.type != gui::NodeType::DataInput) return true;
    // The name the loaded data has in this session's registry: Apply names
    // it after the file (GenerateDatasetName), whatever the graph said.
    if (key == "dataset_name") return false;
    return !IsAbsentDefault(key, value) && !IsUnreadDataInputSetting(node, key);
}

// The CSV reader's quote and missing-value settings at the value their
// absence means to the reader (csv_ingestion_options.h), which Apply writes
// whenever it runs. Not in IsAbsentDefault: run fingerprints already recorded
// count them, and a resume compares those.
bool IsCsvReaderDefault(const std::string& key, const std::string& value) {
    return (key == "quote_char" && value == "\"") || (key == "missing_value_tokens" && value == "na");
}

// What a node holds about this session, not a setting of the saved graph
// (WithoutSessionState): the load state, and what a Data Input's Apply
// writes without changing what is read. Unlike CountsInFingerprint, the
// Data Loader's run controls and the data boundary contract are settings of
// the saved graph.
bool IsSessionParameter(const gui::MLNode& node, const std::string& key, const std::string& value) {
    if (IsLoadState(key)) return true;
    if (node.type != gui::NodeType::DataInput) return false;
    return key == "dataset_name" || IsAbsentDefault(key, value) || IsCsvReaderDefault(key, value) ||
           IsUnreadDataInputSetting(node, key);
}

// The last part of a source path ("data/survival.csv" -> "survival.csv",
// "data/images/" -> "images").
std::string SourceName(const std::string& path) {
    if (path.empty()) return {};
    const std::filesystem::path source(path);
    const std::filesystem::path name = source.filename();
    return (name.empty() ? source.parent_path().filename() : name).string();
}

// The line a Data Input's Apply writes under the node: empty before any
// Apply, then the source's name first ("survival.csv - label time", then
// "survival.csv" and what loaded; "images/"; "file.csv (CyxCloud)"). A
// completed load's line is one whatever source it names (a graph copied
// from another and given a new file keeps the old line until its next load,
// which rewrites it).
bool IsApplyDescription(const gui::MLNode& node, const std::string& description) {
    if (description.empty() || IsDataInputLoadDescription(description)) return true;
    for (const char* key : {"file_path", "folder_path", "cloud_file_name"}) {
        const std::string name = SourceName(Parameter(node, key));
        if (!name.empty() && description.compare(0, name.size(), name) == 0) return true;
    }
    return false;
}

void LeaveOutSessionState(nlohmann::json& nodes) {
    if (!nodes.is_array()) return;
    for (auto& entry : nodes) {
        if (!entry.is_object()) continue;
        gui::MLNode node{};
        node.type = static_cast<gui::NodeType>(entry.value("type", -1));
        const auto parameters = entry.find("parameters");
        const bool has_parameters = parameters != entry.end() && parameters->is_object();
        if (node.type == gui::NodeType::DataInput && has_parameters) {
            for (const auto& [key, value] : parameters->items())
                if (value.is_string()) node.parameters[key] = value.get<std::string>();
        }
        if (has_parameters) {
            for (auto it = parameters->begin(); it != parameters->end();) {
                if (it->is_string() && IsSessionParameter(node, it.key(), it->get_ref<const std::string&>()))
                    it = parameters->erase(it);
                else
                    ++it;
            }
        }
        const auto description = entry.find("description");
        if (node.type == gui::NodeType::DataInput && description != entry.end() && description->is_string() &&
            IsApplyDescription(node, description->get_ref<const std::string&>()))
            entry.erase(description);
    }
}

std::string Sha256Text(const std::string& text) {
    Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error)) return {};
    return digest;
}

std::string FingerprintBy(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                          FingerprintRule rule) {
    std::vector<const gui::MLNode*> sorted;
    // A Mel to Audio node only says how Speak makes sound: with it, without it
    // or with other settings it is the same run (TOFIX251 251.18).
    std::set<int> speak_only;
    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::MelToAudio) speak_only.insert(node.id);
        else sorted.push_back(&node);
    }
    std::sort(sorted.begin(), sorted.end(), [](const gui::MLNode* a, const gui::MLNode* b) { return a->id < b->id; });
    nlohmann::json graph = {{"nodes", nlohmann::json::array()}, {"links", nlohmann::json::array()}};
    for (const gui::MLNode* node : sorted) {
        std::map<std::string, std::string> parameters;
        for (const auto& [key, value] : node->parameters)
            if (CountsInFingerprint(*node, key, value, rule)) parameters[key] = value;
        nlohmann::json entry = {{"id", node->id},
                                {"type", static_cast<int>(node->type)},
                                {"name", node->name},
                                {"parameters", parameters}};
        if (!node->extension_type_id.empty()) {
            entry["extension"] = {node->extension_type_id, node->extension_version, node->extension_content_hash};
        }
        graph["nodes"].push_back(std::move(entry));
    }
    std::map<int, const gui::MLNode*> by_id;
    for (const auto& node : nodes) by_id.emplace(node.id, &node);
    // The id itself for a pin its node does not list.
    const auto pin = [&by_id, rule](int node_id, int pin_id, bool output) {
        const auto node = by_id.find(node_id);
        if (rule != FingerprintRule::kByPlace || node == by_id.end()) return pin_id;
        const auto& pins = output ? node->second->outputs : node->second->inputs;
        const auto it = std::find_if(pins.begin(), pins.end(), [pin_id](const gui::NodePin& p) { return p.id == pin_id; });
        return it == pins.end() ? pin_id : static_cast<int>(it - pins.begin());
    };
    std::vector<std::array<int, 5>> sorted_links;
    for (const auto& link : links)
        if (!speak_only.count(link.from_node) && !speak_only.count(link.to_node))
            sorted_links.push_back({link.from_node, pin(link.from_node, link.from_pin, true), link.to_node,
                                    pin(link.to_node, link.to_pin, false), static_cast<int>(link.type)});
    std::sort(sorted_links.begin(), sorted_links.end());
    for (const auto& link : sorted_links) graph["links"].push_back(link);
    return Sha256Text(graph.dump());
}

}  // namespace

// The nodes and links a graph.cyxgraph holds, as the canvas held them when
// it was written (NodeEditor::GetGraphJson): its top level and each expanded
// subgraph's nodes, which are on the canvas too. A node lists the pins its
// links say the place of. False when it cannot be read.
bool ReadGraphSnapshot(const std::string& graph_json, std::vector<gui::MLNode>& nodes,
                       std::vector<gui::NodeLink>& links) {
    try {
        const nlohmann::json document = nlohmann::json::parse(graph_json);
        const auto list_pin = [&nodes](const nlohmann::json& link, const char* place_key, int node_id, int pin_id,
                                       bool output) {
            constexpr int kMostPins = 1024;  // of a file that may be broken
            const int place = link.value(place_key, -1);
            const auto node =
                std::find_if(nodes.begin(), nodes.end(), [node_id](const gui::MLNode& n) { return n.id == node_id; });
            if (place < 0 || place >= kMostPins || node == nodes.end()) return;
            auto& pins = output ? node->outputs : node->inputs;
            if (pins.size() <= static_cast<size_t>(place)) pins.resize(static_cast<size_t>(place) + 1);
            pins[static_cast<size_t>(place)].id = pin_id;
        };
        const auto read = [&nodes, &links, &list_pin](const nlohmann::json& content) {
            for (const auto& entry : content.at("nodes")) {
                gui::MLNode node{};
                node.id = entry.at("id").get<int>();
                node.type = static_cast<gui::NodeType>(entry.at("type").get<int>());
                node.name = entry.value("name", std::string());
                if (entry.contains("parameters"))
                    node.parameters = entry.at("parameters").get<std::map<std::string, std::string>>();
                if (entry.contains("extension") && entry.at("extension").is_object()) {
                    const auto& block = entry.at("extension");
                    node.extension_type_id = block.value("type_id", std::string());
                    node.extension_version = block.value("version", std::string());
                    node.extension_content_hash = block.value("content_hash", std::string());
                }
                nodes.push_back(std::move(node));
            }
            for (const auto& entry : content.at("links")) {
                gui::NodeLink link{};
                link.id = entry.value("id", 0);
                link.from_node = entry.at("from_node").get<int>();
                link.from_pin = entry.at("from_pin").get<int>();
                link.to_node = entry.at("to_node").get<int>();
                link.to_pin = entry.at("to_pin").get<int>();
                link.type = static_cast<gui::LinkType>(entry.value("link_type", 0));
                list_pin(entry, "from_pin_index", link.from_node, link.from_pin, true);
                list_pin(entry, "to_pin_index", link.to_node, link.to_pin, false);
                links.push_back(link);
            }
        };
        read(document);
        if (document.contains("subgraphs"))
            for (const auto& record : document.at("subgraphs"))
                if (record.value("expanded", false)) read(record);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::string TrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return FingerprintBy(nodes, links, FingerprintRule::kByPlace);
}

std::string EarlierTrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links) {
    return FingerprintBy(nodes, links, FingerprintRule::kBeforeApply);
}

std::string SavedGraphFingerprint(const std::string& recorded, const std::string& graph_json) {
    if (recorded.empty() || graph_json.empty()) return recorded;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    if (!ReadGraphSnapshot(graph_json, nodes, links) || nodes.empty()) return recorded;
    // Only when the recorded fingerprint is an earlier rule's of this very
    // graph: then the graph kept is the one it stands for.
    for (const FingerprintRule rule : {FingerprintRule::kAfterApply, FingerprintRule::kBeforeApply})
        if (FingerprintBy(nodes, links, rule) == recorded)
            return FingerprintBy(nodes, links, FingerprintRule::kByPlace);
    return recorded;
}

nlohmann::json WithoutSessionState(nlohmann::json graph_document) {
    if (!graph_document.is_object()) return graph_document;
    if (const auto nodes = graph_document.find("nodes"); nodes != graph_document.end()) LeaveOutSessionState(*nodes);
    if (const auto subgraphs = graph_document.find("subgraphs");
        subgraphs != graph_document.end() && subgraphs->is_array()) {
        for (auto& record : *subgraphs)
            if (record.is_object() && record.contains("nodes")) LeaveOutSessionState(record["nodes"]);
    }
    return graph_document;
}

namespace {
std::string Short(const nlohmann::json& value) {
    std::string text = value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    if (text.size() > 60) text = text.substr(0, 57) + "...";
    return text;
}

// "/nodes/3/parameters/per" -> "node 'Normalize' parameters/per" (the name
// from whichever document has that node); other paths as they are.
std::string PathWords(const std::string& path, const nlohmann::json& before, const nlohmann::json& after) {
    static const std::string kNodes = "/nodes/";
    if (path.rfind(kNodes, 0) != 0) return path;
    const size_t end = path.find('/', kNodes.size());
    const std::string index = path.substr(kNodes.size(), end == std::string::npos ? std::string::npos : end - kNodes.size());
    if (index.empty() || index.find_first_not_of("0123456789") != std::string::npos) return path;
    const std::string rest = end == std::string::npos ? std::string() : path.substr(end + 1);
    std::string name;
    const nlohmann::json::json_pointer at("/nodes/" + index);
    for (const auto* document : {&before, &after}) {
        if (!document->contains(at)) continue;
        const auto& node = document->at(at);
        if (node.is_object() && node.contains("name") && node["name"].is_string()) {
            name = node["name"].get<std::string>();
            break;
        }
    }
    const std::string who = name.empty() ? "node #" + index : "node '" + name + "'";
    return rest.empty() ? who : who + " " + rest;
}
}  // namespace

std::string GraphDocumentChanges(const std::string& before, const std::string& after, size_t max_changes) {
    const nlohmann::json a = nlohmann::json::parse(before, nullptr, false);
    const nlohmann::json b = nlohmann::json::parse(after, nullptr, false);
    if (a.is_discarded() || b.is_discarded()) return "the graph could not be read to compare";
    const nlohmann::json patch = nlohmann::json::diff(a, b);
    if (patch.empty()) return "no difference";
    std::string out;
    size_t shown = 0;
    for (const auto& op : patch) {
        if (shown == max_changes) {
            out += "; and " + std::to_string(patch.size() - shown) + " more";
            break;
        }
        const std::string kind = op.value("op", "");
        const std::string path = op.value("path", "");
        const std::string where = PathWords(path, a, b);
        const nlohmann::json::json_pointer pointer(path);
        std::string words;
        if (kind == "replace")
            words = where + ": " + (a.contains(pointer) ? Short(a.at(pointer)) : "?") + " -> " + Short(op["value"]);
        else if (kind == "add")
            words = where + ": added " + Short(op["value"]);
        else
            words = where + ": removed " + (a.contains(pointer) ? Short(a.at(pointer)) : std::string());
        out += (shown ? "; " : "") + words;
        ++shown;
    }
    return out;
}

RunIdentity GraphRunIdentity(const std::string& graph_json, const std::vector<gui::MLNode>& nodes,
                             const std::vector<gui::NodeLink>& links, const std::string& project_root) {
    RunIdentity identity;
    identity.graph_json = graph_json;
    identity.graph_fingerprint = TrainingGraphFingerprint(nodes, links);
    std::map<std::string, std::string> files;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        const auto parameter = [&node](const char* key) {
            const auto it = node.parameters.find(key);
            return it == node.parameters.end() ? std::string() : it->second;
        };
        // Images and recordings are read from a folder; the run adds which
        // files it read there (RoleBatchers::folder_fingerprints).
        const std::string category = parameter("file_category");
        const std::string path = parameter(category == "image" || category == "audio" ? "folder_path" : "file_path");
        if (path.empty()) continue;
        std::filesystem::path file(path);
        if (file.is_relative() && !project_root.empty()) file = std::filesystem::path(project_root) / file;
        const auto name = node.parameters.find("dataset_name");
        files[name != node.parameters.end() && !name->second.empty() ? name->second : node.name] =
            file.lexically_normal().string();
    }
    if (!files.empty()) {
        identity.dataset_manifest_json = DataFilesManifestJson(files);
        identity.dataset_fingerprint = Sha256Text(identity.dataset_manifest_json);
    }
    return identity;
}

}  // namespace cyxwiz
