#include "graph_run_identity.h"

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
        "save_best_checkpoint", "checkpoint_dir", "keep_resume_checkpoints", "initialize_from_checkpoint",
        "initialize_from_weights_file"};
    return kKeys.count(key) > 0 || key.rfind("generation_preview", 0) == 0;
}

// What a node records about the data it has loaded in this session (the
// Data Input's dialog writes it on Apply): not a setting, and absent until
// the data is loaded.
bool IsLoadState(const std::string& key) {
    static const std::set<std::string> kKeys = {"configured", "data_loaded", "memory_bytes"};
    return kKeys.count(key) > 0 || key.rfind('_', 0) == 0 || key.rfind("loaded_", 0) == 0 ||
           key.rfind("audit_", 0) == 0;
}

// A Data Input setting at the value its absence means: a graph saved before
// the setting existed, or before its Data Input was applied, is the same graph
// (the audio clip mode, TOFIX251 251.7; no group column, 251.11; the rest of
// the settings Apply writes are TOFIX251 F24).
bool IsAbsentDefault(const std::string& key, const std::string& value) {
    return (key == "audio_clip_mode" && value == "head") || (key == "audio_group_col" && value.empty());
}

std::string Sha256Text(const std::string& text) {
    Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error)) return {};
    return digest;
}

}  // namespace

std::string TrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    std::vector<const gui::MLNode*> sorted;
    for (const auto& node : nodes) sorted.push_back(&node);
    std::sort(sorted.begin(), sorted.end(), [](const gui::MLNode* a, const gui::MLNode* b) { return a->id < b->id; });
    nlohmann::json graph = {{"nodes", nlohmann::json::array()}, {"links", nlohmann::json::array()}};
    for (const gui::MLNode* node : sorted) {
        std::map<std::string, std::string> parameters;
        for (const auto& [key, value] : node->parameters) {
            if (IsLoadState(key) || (node->type == gui::NodeType::DataLoader && IsRunControl(key))) continue;
            if (node->type == gui::NodeType::DataInput && IsAbsentDefault(key, value)) continue;
            parameters[key] = value;
        }
        nlohmann::json entry = {{"id", node->id},
                                {"type", static_cast<int>(node->type)},
                                {"name", node->name},
                                {"parameters", parameters}};
        if (!node->extension_type_id.empty()) {
            entry["extension"] = {node->extension_type_id, node->extension_version, node->extension_content_hash};
        }
        graph["nodes"].push_back(std::move(entry));
    }
    std::vector<std::array<int, 5>> sorted_links;
    for (const auto& link : links)
        sorted_links.push_back({link.from_node, link.from_pin, link.to_node, link.to_pin, static_cast<int>(link.type)});
    std::sort(sorted_links.begin(), sorted_links.end());
    for (const auto& link : sorted_links) graph["links"].push_back(link);
    return Sha256Text(graph.dump());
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
