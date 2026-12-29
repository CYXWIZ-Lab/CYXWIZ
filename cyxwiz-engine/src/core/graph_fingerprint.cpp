#include "graph_fingerprint.h"
#include "graph_topology_utils.h"
#include "training_input_graph.h"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <set>
#include <sstream>

namespace cyxwiz {

namespace {

void Mix(uint64_t& h, std::string_view s) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
}

void Mix(uint64_t& h, int v) {
    char digits[16];
    const auto end = std::to_chars(digits, digits + sizeof(digits), v).ptr;
    Mix(h, std::string_view(digits, static_cast<size_t>(end - digits)));
    Mix(h, "|");
}

}  // namespace

bool IsOutsideTheModel(gui::NodeType type) {
    return type == gui::NodeType::Plot || type == gui::NodeType::Dashboard || type == gui::NodeType::MelToAudio;
}

namespace {

// The sorted view borrows the graph for this call only. The persisted model
// fingerprint and the editor's step snapshots use the same byte order.
struct GraphView {
    std::vector<const gui::MLNode*> sorted_nodes;
    std::vector<const gui::NodeLink*> sorted_links;

    GraphView(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
        std::set<int> left_out;
        sorted_nodes.reserve(nodes.size());
        for (const auto& n : nodes) {
            if (IsOutsideTheModel(n.type)) left_out.insert(n.id);
            else sorted_nodes.push_back(&n);
        }
        const auto by_id = [](const gui::MLNode* a, const gui::MLNode* b) { return a->id < b->id; };
        if (!std::is_sorted(sorted_nodes.begin(), sorted_nodes.end(), by_id))
            std::sort(sorted_nodes.begin(), sorted_nodes.end(), by_id);
        sorted_links.reserve(links.size());
        for (const auto& l : links)
            if (!left_out.count(l.from_node) && !left_out.count(l.to_node)) sorted_links.push_back(&l);
        const auto by_pins = [](const gui::NodeLink* a, const gui::NodeLink* b) {
            if (a->from_node != b->from_node) return a->from_node < b->from_node;
            if (a->from_pin != b->from_pin) return a->from_pin < b->from_pin;
            if (a->to_node != b->to_node) return a->to_node < b->to_node;
            return a->to_pin < b->to_pin;
        };
        if (!std::is_sorted(sorted_links.begin(), sorted_links.end(), by_pins))
            std::sort(sorted_links.begin(), sorted_links.end(), by_pins);
    }

    uint64_t Hash(const std::unordered_set<int>* part = nullptr, bool replay = false) const {
        uint64_t h = 0xcbf29ce484222325ULL;  // FNV offset basis
        for (const gui::MLNode* n : sorted_nodes) {
            if (part && !part->count(n->id) && n->type != gui::NodeType::DataSplit) continue;
            Mix(h, n->id);
            Mix(h, static_cast<int>(n->type));
            // The executor reads pin positions. Reordering pins with the
            // same IDs can change a step without changing a link. Keep this
            // local to run status so saved model hashes stay compatible.
            if (part && (n->inputs.size() > 1 || n->outputs.size() > 1)) {
                Mix(h, "inputs");
                for (const auto& pin : n->inputs) Mix(h, pin.id);
                Mix(h, "outputs");
                for (const auto& pin : n->outputs) Mix(h, pin.id);
            }
            Mix(h, n->name);
            for (const auto& [k, v] : n->parameters) {  // std::map: sorted keys
                // A Data Input's note that its data is in memory, not a setting:
                // Unload from memory or a second Apply changes nothing trained.
                if (k == "data_loaded") continue;
                // A CSV reload can change the storage estimate without changing any input.
                if (replay && n->type == gui::NodeType::DataInput && k == "memory_bytes") continue;
                Mix(h, k);
                Mix(h, v);
                Mix(h, ";");
            }
            // Which extension, version and code: swapping one changes the model.
            if (!n->extension_type_id.empty()) {
                Mix(h, n->extension_type_id);
                Mix(h, n->extension_version);
                Mix(h, n->extension_content_hash);
            }
            Mix(h, "#");
        }
        for (const gui::NodeLink* l : sorted_links) {
            if (part && (!part->count(l->from_node) || !part->count(l->to_node))) continue;
            Mix(h, l->from_node);
            Mix(h, l->from_pin);
            Mix(h, l->to_node);
            Mix(h, l->to_pin);
            Mix(h, static_cast<int>(l->type));
            Mix(h, ">");
        }
        return h;
    }
};

struct RunGraph {
    GraphView view;
    IncomingNodeMap incoming;
    int split_id = -1;
    int training_id = -1;
    std::vector<int> supplied;

    RunGraph(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links)
        : view(nodes, links), incoming(BuildIncomingNodeMap(links)) {
        const auto* split = training_input::FindTrainingSplit(nodes, links);
        if (!split) return;

        // TrainingSplitPolicyOf joins the supplied rows at the training
        // source. A step can therefore depend on inputs wired *after* it.
        split_id = split->id;
        for (const auto& link : links) {
            if (link.to_node != split_id) continue;
            const int slot = training_input::PinIndex(split->inputs, link.to_pin);
            if (slot != 1 && slot != 2) continue;
            const auto* source = training_input::FindNode(nodes, link.from_node);
            if (!source || !training_input::IsSource(*source)) return;
            supplied.push_back(link.from_node);
        }
        if (supplied.empty()) return;
        const int feeder = training_input::FindTrainingFeeder(nodes, links);
        if (feeder < 0) return;
        const auto ancestors = CollectAncestorNodeIds(feeder, incoming);
        for (const auto& node : nodes) {
            if (!training_input::IsSource(node) || !ancestors.count(node.id)) continue;
            if (training_id >= 0) {
                training_id = -1;  // no supplied policy with multiple sources
                return;
            }
            training_id = node.id;
        }
    }

    uint64_t Hash(int id) const {
        auto part = CollectAncestorNodeIds(id, incoming);
        if (training_id >= 0 && part.count(training_id)) {
            part.insert(split_id);
            part.insert(supplied.begin(), supplied.end());
        }
        return view.Hash(&part);
    }
};

}  // namespace

uint64_t ModelGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return GraphView(nodes, links).Hash();
}

uint64_t StudioReplayRevision(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return GraphView(nodes, links).Hash(nullptr, true);
}

uint64_t EditorGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const std::vector<gui::SubgraphData>& subgraphs) {
    uint64_t hash = ModelGraphHash(nodes, links);
    for (const auto& subgraph : subgraphs) {
        Mix(hash, subgraph.subgraph_node_id);
        Mix(hash, subgraph.expanded ? 1 : 0);
        hash ^= ModelGraphHash(subgraph.internal_nodes, subgraph.internal_links);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

uint64_t NodeRunSettingsHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id) {
    if (!training_input::FindNode(nodes, node_id)) return 0;
    return RunGraph(nodes, links).Hash(node_id);
}

void SnapshotNodeRunSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                             const std::vector<int>& ids, std::map<int, uint64_t>& settings) {
    const RunGraph graph(nodes, links);
    std::unordered_set<int> present;
    present.reserve(nodes.size());
    for (const auto& node : nodes) present.insert(node.id);
    for (int id : ids) settings[id] = present.count(id) ? graph.Hash(id) : 0;
}

std::string ModelGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    std::ostringstream out;
    out << std::hex << ModelGraphHash(nodes, links);
    return out.str();
}

}  // namespace cyxwiz
