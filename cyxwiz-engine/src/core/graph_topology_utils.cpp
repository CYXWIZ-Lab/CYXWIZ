#include "graph_topology_utils.h"
#include "training_input_graph.h"

#include <queue>
#include <unordered_map>

namespace cyxwiz {

int TrainingInputFeeder(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return training_input::FindTrainingFeeder(nodes, links);
}

std::unordered_set<int> CollectReachableNodeIds(
    int source_node_id,
    const std::vector<gui::NodeLink>& links) {

    std::unordered_map<int, std::vector<int>> outgoing;
    outgoing.reserve(links.size());
    for (const auto& link : links) {
        outgoing[link.from_node].push_back(link.to_node);
    }

    std::unordered_set<int> visited;
    std::queue<int> pending;
    visited.insert(source_node_id);
    pending.push(source_node_id);

    while (!pending.empty()) {
        const int current = pending.front();
        pending.pop();

        auto it = outgoing.find(current);
        if (it == outgoing.end()) {
            continue;
        }

        for (int next : it->second) {
            if (visited.insert(next).second) {
                pending.push(next);
            }
        }
    }

    return visited;
}

std::unordered_set<int> CollectAncestorNodeIds(
    int sink_node_id,
    const std::vector<gui::NodeLink>& links) {
    return CollectAncestorNodeIds(sink_node_id, BuildIncomingNodeMap(links));
}

IncomingNodeMap BuildIncomingNodeMap(const std::vector<gui::NodeLink>& links) {
    IncomingNodeMap incoming;
    incoming.reserve(links.size());
    for (const auto& link : links) {
        incoming[link.to_node].push_back(link.from_node);
    }
    return incoming;
}

std::unordered_set<int> CollectAncestorNodeIds(
    int sink_node_id,
    const IncomingNodeMap& incoming) {

    return CollectAncestorsOf({sink_node_id}, incoming);
}

std::unordered_set<int> CollectAncestorsOf(
    const std::vector<int>& sink_ids,
    const IncomingNodeMap& incoming) {
    std::unordered_set<int> visited;
    std::queue<int> pending;
    for (int id : sink_ids)
        if (visited.insert(id).second) pending.push(id);

    while (!pending.empty()) {
        const int current = pending.front();
        pending.pop();

        auto it = incoming.find(current);
        if (it == incoming.end()) {
            continue;
        }

        for (int previous : it->second) {
            if (visited.insert(previous).second) {
                pending.push(previous);
            }
        }
    }

    return visited;
}

bool CollectRowCountChecks(int start, const std::map<int, std::vector<int>>& downstream,
                           const std::function<bool(int)>& is_check, std::vector<int>& checks) {
    checks.clear();
    std::unordered_set<int> seen{start};
    for (int at = start;;) {
        const auto it = downstream.find(at);
        if (it == downstream.end() || it->second.size() != 1) return true;
        at = it->second.front();
        if (!is_check(at)) return true;
        if (!seen.insert(at).second) {
            checks.clear();
            return false;
        }
        checks.push_back(at);
    }
}

bool HasOutgoingLink(
    int node_id,
    const std::vector<gui::NodeLink>& links) {

    for (const auto& link : links) {
        if (link.from_node == node_id) {
            return true;
        }
    }
    return false;
}

const gui::MLNode* FindFirstReachableNodeOfType(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& reachable_node_ids,
    gui::NodeType type) {

    for (const auto& node : nodes) {
        if (node.type == type &&
            reachable_node_ids.count(node.id) > 0) {
            return &node;
        }
    }
    return nullptr;
}

namespace {

std::string Parameter(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

} // namespace

std::vector<int> CollectDataInputsToLoad(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::function<bool(const std::string& dataset_name)>& is_loaded) {

    // What training reads: the Data Loaders, and the Data Split (a graph that
    // trains nothing is cross-validated from its Data Split's rows).
    std::vector<int> readers;
    for (const auto& node : nodes)
        if (node.type == gui::NodeType::DataLoader || node.type == gui::NodeType::DataSplit) readers.push_back(node.id);
    if (readers.empty()) return {};
    const auto feeding = CollectAncestorsOf(readers, BuildIncomingNodeMap(links));
    std::vector<int> ids;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataInput || !feeding.count(node.id)) continue;
        const std::string source_type = Parameter(node, "source_type");
        if (!source_type.empty() && source_type != "file") continue;
        const std::string file = Parameter(node, "file_path");
        const std::string folder = Parameter(node, "folder_path");
        if (file.empty() && folder.empty()) continue;
        const std::string dataset = Parameter(node, "dataset_name");
        if (!dataset.empty() && is_loaded(dataset)) continue;
        ids.push_back(node.id);
    }
    return ids;
}

} // namespace cyxwiz
