#pragma once

// The committed example graphs, for the tests that compile them: found from
// the working folder and loaded the way the canvas loads a starter (each node
// made by CreateGraphNode, so its pins are the registry's, then linked by pin
// index), or by the editor's document loader when the file is a saved graph.
// A test that uses it compiles src/gui/node_type_import_registry.cpp or links
// the engine library.

#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/gui/node_type_import_registry.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test {

inline std::filesystem::path FindRepoRoot() {
    namespace fs = std::filesystem;
    for (auto dir = fs::current_path(); !dir.empty(); dir = dir.parent_path()) {
        if (fs::exists(dir / "examples" / "cyxgraph") && fs::exists(dir / "cyxwiz-engine" / "CMakeLists.txt"))
            return dir;
        if (dir.parent_path() == dir) break;
    }
    return fs::current_path();
}

// "$name" -> the template parameter's default.
inline std::string SubstituteTemplateDefaults(std::string value, const std::map<std::string, std::string>& defaults) {
    for (const auto& [name, default_value] : defaults) {
        const std::string token = "$" + name;
        for (size_t at = value.find(token); at != std::string::npos; at = value.find(token, at + default_value.size()))
            value.replace(at, token.size(), default_value);
    }
    return value;
}

// False with the reason. Throws what nlohmann::json and std::map throw on a
// template that lacks a field.
inline bool LoadExampleGraph(const std::filesystem::path& path, std::vector<::gui::MLNode>& nodes,
                             std::vector<::gui::NodeLink>& links, std::string& error) {
    using json = nlohmann::json;
    std::ifstream in(path);
    if (!in) {
        error = "cannot be opened";
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json document = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (document.is_discarded()) {
        error = "not JSON";
        return false;
    }
    if (!document.contains("template")) {
        GraphDocument graph;
        const bool parsed = ParseGraphDocument(text, graph, error);
        nodes = std::move(graph.nodes);
        links = std::move(graph.links);
        return parsed;
    }
    std::map<std::string, std::string> defaults;
    for (const auto& parameter : document.value("parameters", json::array()))
        defaults[parameter.at("name").get<std::string>()] = parameter.value("default_value", std::string());
    const json& graph = document.at("template");
    int next_node_id = 1, next_pin_id = 1, next_link_id = 1;
    std::map<std::string, size_t> index_of;
    for (const auto& node_json : graph.at("nodes")) {
        const std::string type_name = node_json.at("type").get<std::string>();
        const auto type = ::gui::ResolveNodeTypeImportName(type_name);
        if (!type) {
            error = "unknown node type " + type_name;
            return false;
        }
        ::gui::MLNode node = ::gui::CreateGraphNode(*type, node_json.value("name", type_name), next_node_id, next_pin_id);
        const json params = node_json.value("params", json::object());
        for (const auto& [key, value] : params.items())
            node.parameters[key] =
                SubstituteTemplateDefaults(value.is_string() ? value.get<std::string>() : value.dump(), defaults);
        index_of[node_json.at("id").get<std::string>()] = nodes.size();
        nodes.push_back(std::move(node));
    }
    for (const auto& link_json : graph.at("links")) {
        const auto& from = nodes.at(index_of.at(link_json.at("from").get<std::string>()));
        const auto& to = nodes.at(index_of.at(link_json.at("to").get<std::string>()));
        const size_t from_pin = link_json.value("from_pin", 0), to_pin = link_json.value("to_pin", 0);
        if (from_pin >= from.outputs.size() || to_pin >= to.inputs.size()) {
            error = "link " + from.name + " -> " + to.name + " names a missing pin";
            return false;
        }
        links.push_back({next_link_id++, from.id, from.outputs[from_pin].id, to.id, to.inputs[to_pin].id});
    }
    return true;
}

// What the Engine's data loaders tell the compiler about a Data Input's
// category (gui/loaders/data_loader.cpp installs these in the Engine), no
// dataset loaded.
inline void InstallUnloadedDatasetHooks() {
    GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "text" || category == "image" || category == "audio";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<PreprocessingDomain> {
        if (category == "text") return PreprocessingDomain::Text;
        if (category == "image") return PreprocessingDomain::Image;
        if (category == "audio") return PreprocessingDomain::Audio;
        if (category == "timeseries") return PreprocessingDomain::TimeSeries;
        return PreprocessingDomain::Tabular;
    };
    SetGraphCompilerDatasetHooks(std::move(hooks));
}

}  // namespace cyxwiz::test
