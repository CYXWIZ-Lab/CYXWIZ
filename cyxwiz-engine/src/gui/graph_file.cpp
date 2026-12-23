#include "graph_file.h"

#include "../core/graph_node_factory.h"
#include "node_import_guardrails.h"
#include "patterns/pattern_library.h"
#include "subgraph_document.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>

namespace gui {

bool ReadGraphFile(const std::filesystem::path& file, cyxwiz::GraphDocument& out, std::string& error) {
    out = {};
    error.clear();
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        error = "The file cannot be opened.";
        return false;
    }
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const nlohmann::json root = nlohmann::json::parse(text, nullptr, false);
    if (!root.is_object() || !root.contains("template")) return cyxwiz::ParseGraphDocument(text, out, error);

    const auto& library = patterns::PatternLibrary::Instance();
    patterns::Pattern pattern;
    int factory_node_id = 1;  // the library numbers the nodes itself
    const auto create = [&](NodeType type, const std::string& name) {
        return CreateGraphNode(type, name, factory_node_id, out.next_pin_id);
    };
    const auto name = file.stem().u8string();
    return library.ReadPatternText(text, std::string(name.begin(), name.end()), pattern, &error) &&
           library.InstantiatePatternWithCreator(pattern, {}, out.nodes, out.links, out.next_node_id, out.next_link_id,
                                                 ImVec2(0, 0), create, &error);
}

std::string GraphFileText(const cyxwiz::GraphDocument& graph) {
    const bool legacy_boundary = std::any_of(graph.nodes.begin(), graph.nodes.end(), [](const MLNode& node) {
        const auto it = node.parameters.find("data_boundary_pin_contract");
        return it != node.parameters.end() && it->second == "legacy.v1";
    });
    nlohmann::json document = detail::CreateSerializedGraphDocument("1.0", legacy_boundary);
    detail::WriteEditorGraphContent(document, graph.nodes, graph.links, {}, {});
    return document.dump(4);
}

}  // namespace gui
