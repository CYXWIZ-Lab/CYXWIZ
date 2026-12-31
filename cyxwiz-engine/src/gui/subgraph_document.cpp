#include "subgraph_document.h"
#include "../core/extension_node_document.h"
#include "../core/graph_fingerprint.h"
#include "../core/graph_pin_identity.h"
#include "../core/preparation_recipe.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace gui::detail {
namespace {
using json = nlohmann::json;
[[noreturn]] void Invalid(const std::string& reason) {
    throw std::runtime_error("Subgraph document: " + reason);
}
const MLNode& Node(const std::vector<MLNode>& nodes, int id) {
    const auto it = std::find_if(nodes.begin(), nodes.end(),
        [id](const MLNode& n) { return n.id == id; });
    if (it == nodes.end()) Invalid("missing node " + std::to_string(id));
    return *it;
}
// A canvas position to a hundredth of a grid unit: a node set back where it
// was (undo) reads back as -159.99998 for -160, and the saved graph (and the
// unsaved check, which compares it) should not see that as a change.
double CanvasUnits(float value) { return std::round(static_cast<double>(value) * 100.0) / 100.0; }

json Nodes(const std::vector<MLNode>& nodes, const std::map<int, ImVec2>& positions) {
    json result = json::array();
    result.get_ref<json::array_t&>().reserve(nodes.size());
    for (const auto& node : nodes) {
        const auto it = positions.find(node.id);
        const auto pos = it == positions.end()
            ? ImVec2(node.initial_pos_x, node.initial_pos_y) : it->second;
        json entry = {{"id", node.id}, {"type", static_cast<int>(node.type)},
            {"category", static_cast<int>(node.category)}, {"name", node.name},
            {"description", node.description}, {"parameters", node.parameters},
            {cyxwiz::graph_pins::kKey, cyxwiz::graph_pins::Save(node)},
            {"pos_x", CanvasUnits(pos.x)}, {"pos_y", CanvasUnits(pos.y)}};
        // An extension node is identified by its type id and keeps its pins.
        if (node.type == NodeType::PluginCustom) entry["extension"] = cyxwiz::WriteExtensionBlock(node);
        result.push_back(std::move(entry));
    }
    return result;
}
int PinIndex(const std::vector<NodePin>& pins, int id) {
    for (size_t i = 0; i < pins.size(); ++i)
        if (pins[i].id == id) return static_cast<int>(i);
    Invalid("link or boundary references missing pin " + std::to_string(id));
}
json Links(const std::vector<NodeLink>& links, const std::vector<MLNode>& nodes) {
    json result = json::array();
    if (links.empty()) return result;
    result.get_ref<json::array_t&>().reserve(links.size());
    // Two linear searches per link made large canvas saves quadratic.
    std::unordered_map<int, const MLNode*> by_id;
    by_id.reserve(nodes.size());
    for (const auto& node : nodes) by_id.emplace(node.id, &node);
    const auto endpoint = [&](int id) -> const MLNode& {
        const auto found = by_id.find(id);
        if (found == by_id.end()) Invalid("missing node " + std::to_string(id));
        return *found->second;
    };
    for (const auto& link : links) {
        result.push_back({{"id", link.id}, {"from_node", link.from_node},
            {"from_pin", link.from_pin}, {"to_node", link.to_node},
            {"to_pin", link.to_pin}, {"link_type", static_cast<int>(link.type)},
            {"from_pin_index", PinIndex(endpoint(link.from_node).outputs, link.from_pin)},
            {"to_pin_index", PinIndex(endpoint(link.to_node).inputs, link.to_pin)}});
    }
    return result;
}
json Bindings(const std::vector<int>& mappings, const std::vector<MLNode>& nodes, bool input) {
    json result = json::array();
    for (int pin : mappings) {
        bool found = false;
        for (const auto& node : nodes) {
            const auto& pins = input ? node.inputs : node.outputs;
            for (size_t i = 0; i < pins.size(); ++i) {
                if (pins[i].id != pin) continue;
                if (found) Invalid("ambiguous boundary pin");
                result.push_back({{"node_id", node.id}, {"pin_index", i}});
                found = true;
            }
        }
        if (!found) Invalid("boundary target no longer exists");
    }
    return result;
}
const NodePin& BoundPin(const json& binding, const std::vector<MLNode>& nodes, bool input) {
    const auto& node = Node(nodes, binding.at("node_id").get<int>());
    const auto& pins = input ? node.inputs : node.outputs;
    const int index = binding.at("pin_index").get<int>();
    if (index < 0 || static_cast<size_t>(index) >= pins.size()) Invalid("boundary pin index out of range");
    return pins[static_cast<size_t>(index)];
}
std::set<int> InternalIds(const json& record) {
    std::set<int> result;
    for (const auto& node : record.at("nodes")) result.insert(node.at("id").get<int>());
    return result;
}
}

void CaptureExpandedSubgraph(SubgraphData& data, const std::vector<MLNode>& nodes,
                             const std::vector<NodeLink>& links) {
    if (!data.expanded) return;
    std::set<int> ids;
    for (auto& internal : data.internal_nodes) {
        internal = Node(nodes, internal.id);
        ids.insert(internal.id);
    }
    data.internal_links.clear();
    for (const auto& link : links) {
        const bool from = ids.count(link.from_node) != 0;
        const bool to = ids.count(link.to_node) != 0;
        if (from != to) Invalid("connect external nodes through the subgraph boundary pins");
        if (from && to) data.internal_links.push_back(link);
    }
}

std::vector<std::string> DropGoneBoundaryPins(std::vector<MLNode>& nodes, std::vector<NodeLink>& links,
                                              std::vector<SubgraphData>& subgraphs) {
    std::vector<std::string> removed;
    const auto live = [&nodes](int id) -> MLNode* {
        const auto it = std::find_if(nodes.begin(), nodes.end(), [id](const MLNode& node) { return node.id == id; });
        return it == nodes.end() ? nullptr : &*it;
    };
    const auto has = [](const std::vector<NodePin>& pins, int id) {
        return std::any_of(pins.begin(), pins.end(), [id](const NodePin& pin) { return pin.id == id; });
    };
    for (auto& data : subgraphs) {
        MLNode* wrapper = data.expanded ? live(data.subgraph_node_id) : nullptr;
        if (!wrapper) continue;
        for (const bool input : {true, false}) {
            auto& mappings = input ? data.input_pin_mappings : data.output_pin_mappings;
            auto& pins = input ? wrapper->inputs : wrapper->outputs;
            for (size_t i = std::min(mappings.size(), pins.size()); i-- > 0;) {
                // The stored copy still has the pin of a member that lost it.
                const auto owner = std::find_if(data.internal_nodes.begin(), data.internal_nodes.end(), [&](const MLNode& node) {
                    return has(input ? node.inputs : node.outputs, mappings[i]);
                });
                const MLNode* member = owner == data.internal_nodes.end() ? nullptr : live(owner->id);
                if (!member || has(input ? member->inputs : member->outputs, mappings[i])) continue;
                std::erase_if(links, [&](const NodeLink& link) {
                    if (input ? link.to_node != wrapper->id || link.to_pin != pins[i].id
                              : link.from_node != wrapper->id || link.from_pin != pins[i].id) return false;
                    const MLNode* other = live(input ? link.from_node : link.to_node);
                    removed.push_back("Removed the link " + std::string(input ? "to" : "from") + " '" + wrapper->name + "' " +
                                      pins[i].name + (input ? " from '" : " to '") + (other ? other->name : std::string()) +
                                      "' (link #" + std::to_string(link.id) + "): '" + member->name + "' inside it no longer has that pin");
                    return true;
                });
                pins.erase(pins.begin() + static_cast<std::ptrdiff_t>(i));
                mappings.erase(mappings.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }
    }
    return removed;
}

void WriteEditorGraphContent(json& document, const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links, const std::vector<SubgraphData>& subgraphs,
    const std::map<int, ImVec2>& positions) {
    // A flat graph already has its outer nodes and links. Avoid copying all
    // node parameters, then building a second JSON tree just to discard it.
    if (subgraphs.empty()) {
        document["nodes"] = Nodes(nodes, positions);
        document["links"] = Links(links, nodes);
        if (document.contains("subgraphs") || document.contains("subgraph_contract_version") ||
            std::any_of(nodes.begin(), nodes.end(), [](const auto& n) { return n.type == NodeType::Subgraph; })) {
            (void)FlattenSubgraphDocument(document);
        }
        return;
    }
    std::set<int> internal_ids, internal_link_ids;
    json records = json::array();
    for (const auto& saved : subgraphs) {
        SubgraphData expanded;
        if (saved.expanded) {
            expanded = saved;
            CaptureExpandedSubgraph(expanded, nodes, links);
        }
        const auto& data = saved.expanded ? expanded : saved;
        const auto& wrapper = Node(nodes, data.subgraph_node_id);
        if (wrapper.type != NodeType::Subgraph) Invalid("owner is not a Subgraph node");
        for (const auto& node : data.internal_nodes) internal_ids.insert(node.id);
        for (const auto& link : data.internal_links) internal_link_ids.insert(link.id);
        records.push_back({{"node_id", data.subgraph_node_id}, {"expanded", data.expanded},
            {"nodes", Nodes(data.internal_nodes, positions)},
            {"links", Links(data.internal_links, data.internal_nodes)},
            {"inputs", Bindings(data.input_pin_mappings, data.internal_nodes, true)},
            {"outputs", Bindings(data.output_pin_mappings, data.internal_nodes, false)}});
        if (wrapper.inputs.size() != data.input_pin_mappings.size() ||
            wrapper.outputs.size() != data.output_pin_mappings.size()) Invalid("boundary count mismatch");
    }
    std::vector<MLNode> outer_nodes;
    std::vector<NodeLink> outer_links;
    for (const auto& node : nodes) if (!internal_ids.count(node.id)) outer_nodes.push_back(node);
    for (const auto& link : links) if (!internal_link_ids.count(link.id)) outer_links.push_back(link);
    document["nodes"] = Nodes(outer_nodes, positions);
    document["links"] = Links(outer_links, outer_nodes);
    if (!records.empty()) {
        document["subgraph_contract_version"] = 1;
        document["subgraphs"] = std::move(records);
    }
    // Validate before opening/truncating the destination file.
    (void)FlattenSubgraphDocument(document);
}

json FlattenSubgraphDocument(const json& document) {
    json flat = document;
    // Leave legacy non-composite graph validation to the existing loader.
    const bool has_wrapper = std::any_of(document.at("nodes").begin(), document.at("nodes").end(),
        [](const json& node) { return node.value("type", -1) == static_cast<int>(NodeType::Subgraph); });
    if (!has_wrapper && !document.contains("subgraphs") && !document.contains("subgraph_contract_version")) return flat;
    std::set<int> wrappers, node_ids, link_ids, owners;
    auto unique_id = [](const json& object, std::set<int>& ids) {
        if (!object.at("id").is_number_integer()) Invalid("node/link id must be an integer");
        const int id = object.at("id").get<int>();
        if (id <= 0 || id == std::numeric_limits<int>::max() || !ids.insert(id).second)
            Invalid("invalid or duplicate node/link id");
        return id;
    };
    for (const auto& node : document.at("nodes")) {
        const int id = unique_id(node, node_ids);
        if (node.at("type").get<int>() == static_cast<int>(NodeType::Subgraph)) wrappers.insert(id);
    }
    for (const auto& link : document.at("links")) unique_id(link, link_ids);
    if (!document.contains("subgraphs")) {
        if (!wrappers.empty() || document.contains("subgraph_contract_version"))
            Invalid("missing subgraph contents; this legacy file saved only a wrapper. Recreate the subgraph from the original nodes.");
        return flat;
    }
    if (!document.contains("subgraph_contract_version") ||
        !document.at("subgraph_contract_version").is_number_integer() ||
        document.at("subgraph_contract_version").get<int>() != 1) Invalid("unsupported contract version");
    if (!document.at("subgraphs").is_array()) Invalid("subgraphs must be an array");
    for (const auto& record : document.at("subgraphs")) {
        if (!record.at("node_id").is_number_integer()) Invalid("owner id must be an integer");
        const int owner = record.at("node_id").get<int>();
        if (!wrappers.count(owner) || !owners.insert(owner).second) Invalid("missing or duplicate subgraph owner");
        (void)record.at("expanded").get<bool>();
        if (!record.at("nodes").is_array() || record.at("nodes").empty() ||
            !record.at("links").is_array()) Invalid("expected internal nodes and links arrays");
        for (const auto& node : record.at("nodes")) {
            unique_id(node, node_ids);
            if (node.at("type").get<int>() == static_cast<int>(NodeType::Subgraph))
                Invalid("nested subgraphs are not supported by contract version 1");
            flat["nodes"].push_back(node);
        }
        const auto ids = InternalIds(record);
        for (const auto& link : record.at("links")) {
            unique_id(link, link_ids);
            if (!ids.count(link.at("from_node").get<int>()) || !ids.count(link.at("to_node").get<int>()))
                Invalid("internal link crosses a subgraph boundary");
            flat["links"].push_back(link);
        }
        for (const char* side : {"inputs", "outputs"}) {
            if (!record.at(side).is_array()) Invalid("boundary must be an array");
            for (const auto& binding : record.at(side)) {
                if (!binding.at("node_id").is_number_integer() || !binding.at("pin_index").is_number_integer())
                    Invalid("boundary node id and pin index must be integers");
                if (!ids.count(binding.at("node_id").get<int>()) || binding.at("pin_index").get<int>() < 0)
                    Invalid("invalid boundary target");
            }
        }
    }
    if (owners != wrappers) Invalid("missing subgraph contents");
    // Parent edges may only address parent nodes. Internal edges were checked above.
    std::set<int> outer;
    for (const auto& node : document.at("nodes")) outer.insert(node.at("id").get<int>());
    for (const auto& link : document.at("links"))
        if (!outer.count(link.at("from_node").get<int>()) || !outer.count(link.at("to_node").get<int>()))
            Invalid("parent link crosses a subgraph boundary");
    return flat;
}

void RestoreSubgraphPins(const json& document, std::vector<MLNode>& nodes, int& next_pin_id) {
    if (!document.contains("subgraphs")) return;
    for (const auto& record : document.at("subgraphs")) {
        auto it = std::find_if(nodes.begin(), nodes.end(), [&](const MLNode& node) {
            return node.id == record.at("node_id").get<int>();
        });
        if (it == nodes.end()) Invalid("missing loaded wrapper");
        it->inputs.clear();
        it->outputs.clear();
        for (bool input : {true, false}) {
            auto& pins = input ? it->inputs : it->outputs;
            for (const auto& binding : record.at(input ? "inputs" : "outputs")) {
                NodePin pin = BoundPin(binding, nodes, input);
                if (next_pin_id == std::numeric_limits<int>::max()) Invalid("pin ID capacity exceeded");
                pin.id = next_pin_id++;
                pins.push_back(std::move(pin));
            }
        }
    }
}

std::vector<SubgraphData> RestoreSubgraphContents(const json& document,
    std::vector<MLNode>& nodes, std::vector<NodeLink>& links) {
    std::vector<SubgraphData> result;
    std::set<int> hidden_nodes, hidden_links;
    if (!document.contains("subgraphs")) return result;
    for (const auto& record : document.at("subgraphs")) {
        SubgraphData data{};
        data.subgraph_node_id = record.at("node_id").get<int>();
        data.expanded = record.at("expanded").get<bool>();
        for (const auto& node : record.at("nodes")) {
            const int id = node.at("id").get<int>();
            data.internal_nodes.push_back(Node(nodes, id));
            if (!data.expanded) hidden_nodes.insert(id);
        }
        for (const auto& entry : record.at("links")) {
            const int id = entry.at("id").get<int>();
            const auto it = std::find_if(links.begin(), links.end(), [id](const NodeLink& link) { return link.id == id; });
            if (it == links.end()) Invalid("internal link failed to load");
            data.internal_links.push_back(*it);
            if (!data.expanded) hidden_links.insert(id);
        }
        for (const auto& binding : record.at("inputs")) data.input_pin_mappings.push_back(BoundPin(binding, nodes, true).id);
        for (const auto& binding : record.at("outputs")) data.output_pin_mappings.push_back(BoundPin(binding, nodes, false).id);
        result.push_back(std::move(data));
    }
    std::erase_if(nodes, [&](const MLNode& node) { return hidden_nodes.count(node.id); });
    std::erase_if(links, [&](const NodeLink& link) { return hidden_links.count(link.id); });
    return result;
}

RunGraph LowerEditorGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
    const std::vector<SubgraphData>& subgraphs, std::string* error) {
    RunGraph drawn{nodes, links};
    if (subgraphs.empty()) return drawn;
    json lowered;
    try {
        json document;
        WriteEditorGraphContent(document, nodes, links, subgraphs, {});
        lowered = cyxwiz::LowerPreparationRecipes(document);
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return drawn;
    }
    // A step is a node of the graph, else one inside a subgraph.
    const auto find = [&](int id) -> const MLNode* {
        for (const auto& n : nodes)
            if (n.id == id) return &n;
        for (const auto& data : subgraphs)
            for (const auto& internal : data.internal_nodes)
                if (internal.id == id) return &internal;
        return nullptr;
    };
    RunGraph run;
    for (const auto& n : lowered.at("nodes"))
        if (const MLNode* found = find(n.at("id").get<int>())) run.nodes.push_back(*found);
    const auto pin_of = [&](int node_id, int index, bool input) {
        for (const auto& n : run.nodes)
            if (n.id == node_id) {
                const auto& pins = input ? n.inputs : n.outputs;
                return index >= 0 && index < static_cast<int>(pins.size()) ? pins[static_cast<size_t>(index)].id : -1;
            }
        return -1;
    };
    int next_id = 1;
    for (const auto& l : lowered.at("links")) {
        NodeLink link;
        link.id = next_id++;
        link.from_node = l.at("from_node").get<int>();
        link.to_node = l.at("to_node").get<int>();
        link.from_pin = pin_of(link.from_node, l.value("from_pin_index", 0), false);
        link.to_pin = pin_of(link.to_node, l.value("to_pin_index", 0), true);
        // Kept: the model fingerprint reads it (Links() writes it).
        link.type = static_cast<LinkType>(l.value("link_type", static_cast<int>(LinkType::TensorFlow)));
        if (link.from_pin < 0 || link.to_pin < 0) continue;
        run.links.push_back(link);
    }
    return run;
}

std::string EditorModelFingerprint(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
    const std::vector<SubgraphData>& subgraphs) {
    const RunGraph run = LowerEditorGraph(nodes, links, subgraphs);
    return cyxwiz::ModelGraphFingerprint(run.nodes, run.links);
}
}
