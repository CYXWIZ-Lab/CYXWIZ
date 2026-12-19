#include "graph_fingerprint.h"

#include <algorithm>
#include <set>
#include <sstream>

namespace cyxwiz {

namespace {

void Mix(uint64_t& h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
}

void Mix(uint64_t& h, int v) {
    Mix(h, std::to_string(v));
    Mix(h, std::string(1, '|'));
}

}  // namespace

bool IsVisualizationNode(gui::NodeType type) {
    return type == gui::NodeType::Plot || type == gui::NodeType::Dashboard;
}

uint64_t ModelGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    uint64_t h = 0xcbf29ce484222325ULL;  // FNV offset basis

    std::set<int> left_out;
    std::vector<const gui::MLNode*> sorted_nodes;
    sorted_nodes.reserve(nodes.size());
    for (const auto& n : nodes) {
        if (IsVisualizationNode(n.type)) left_out.insert(n.id);
        else sorted_nodes.push_back(&n);
    }
    std::sort(sorted_nodes.begin(), sorted_nodes.end(),
              [](const gui::MLNode* a, const gui::MLNode* b) { return a->id < b->id; });
    for (const gui::MLNode* n : sorted_nodes) {
        Mix(h, n->id);
        Mix(h, static_cast<int>(n->type));
        Mix(h, n->name);
        for (const auto& [k, v] : n->parameters) {  // std::map: sorted keys
            // A Data Input's note that its data is in memory, not a setting:
            // Unload from memory or a second Apply changes nothing trained.
            if (k == "data_loaded") continue;
            Mix(h, k);
            Mix(h, v);
            Mix(h, std::string(1, ';'));
        }
        // Which extension, version and code: swapping one changes the model.
        if (!n->extension_type_id.empty()) {
            Mix(h, n->extension_type_id);
            Mix(h, n->extension_version);
            Mix(h, n->extension_content_hash);
        }
        Mix(h, std::string(1, '#'));
    }

    std::vector<const gui::NodeLink*> sorted_links;
    sorted_links.reserve(links.size());
    for (const auto& l : links)
        if (!left_out.count(l.from_node) && !left_out.count(l.to_node)) sorted_links.push_back(&l);
    std::sort(sorted_links.begin(), sorted_links.end(), [](const gui::NodeLink* a, const gui::NodeLink* b) {
        if (a->from_node != b->from_node) return a->from_node < b->from_node;
        if (a->from_pin != b->from_pin) return a->from_pin < b->from_pin;
        if (a->to_node != b->to_node) return a->to_node < b->to_node;
        return a->to_pin < b->to_pin;
    });
    for (const gui::NodeLink* l : sorted_links) {
        Mix(h, l->from_node);
        Mix(h, l->from_pin);
        Mix(h, l->to_node);
        Mix(h, l->to_pin);
        Mix(h, static_cast<int>(l->type));
        Mix(h, std::string(1, '>'));
    }
    return h;
}

uint64_t NodeRunSettingsHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id) {
    if (std::none_of(nodes.begin(), nodes.end(), [node_id](const gui::MLNode& n) { return n.id == node_id; })) return 0;
    std::set<int> upstream = {node_id};
    for (bool grew = true; grew;) {
        grew = false;
        for (const auto& l : links)
            if (upstream.count(l.to_node) && upstream.insert(l.from_node).second) grew = true;
    }
    std::vector<gui::MLNode> part;
    for (const auto& n : nodes)
        if (upstream.count(n.id) || n.type == gui::NodeType::DataSplit) part.push_back(n);
    std::vector<gui::NodeLink> part_links;
    for (const auto& l : links)
        if (upstream.count(l.from_node) && upstream.count(l.to_node)) part_links.push_back(l);
    return ModelGraphHash(part, part_links);
}

std::string ModelGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    std::ostringstream out;
    out << std::hex << ModelGraphHash(nodes, links);
    return out.str();
}

}  // namespace cyxwiz
