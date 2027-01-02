#pragma once

#include "graph_model.h"

#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

// The node with this id; null when the graph has none.
inline const gui::MLNode* NodeById(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& node : nodes)
        if (node.id == id) return &node;
    return nullptr;
}

std::unordered_set<int> CollectReachableNodeIds(
    int source_node_id,
    const std::vector<gui::NodeLink>& links);

std::unordered_set<int> CollectAncestorNodeIds(
    int sink_node_id,
    const std::vector<gui::NodeLink>& links);

// Each node's direct upstream nodes (to_node -> from_nodes): built once for
// several ancestor walks over one graph (the editor's per-frame pin sync).
using IncomingNodeMap = std::unordered_map<int, std::vector<int>>;
IncomingNodeMap BuildIncomingNodeMap(const std::vector<gui::NodeLink>& links);
// The nodes `sink_node_id` is reached from, itself included.
std::unordered_set<int> CollectAncestorNodeIds(
    int sink_node_id,
    const IncomingNodeMap& incoming);

// Walk the union once even when several losses or loaders share a long prefix.
std::unordered_set<int> CollectAncestorsOf(
    const std::vector<int>& sink_ids,
    const IncomingNodeMap& incoming);

// Follow only an unbranched chain. A cycle invalidates the whole chain.
bool CollectRowCountChecks(int start, const std::map<int, std::vector<int>>& downstream,
                           const std::function<bool(int)>& is_check, std::vector<int>& checks);

bool HasOutgoingLink(
    int node_id,
    const std::vector<gui::NodeLink>& links);

const gui::MLNode* FindFirstReachableNodeOfType(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& reachable_node_ids,
    gui::NodeType type);

// The node wired into the Data Split's Training Dataset input (the Data
// Loader's input without a Split) from its main result (output 0); -1 if none.
int TrainingInputFeeder(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The pins of an Audio Augmentation that read recordings of their own
// (TOFIX251 251.21a): noise recordings, and room recordings (impulse
// responses). A Data Input is wired straight to them, with no Data Split and
// no Data Loader between: what it holds are no rows of the run.
inline constexpr const char* kNoisePin = "Noise";
inline constexpr const char* kRoomsPin = "Rooms";

// A link into one of these pins.
struct RecordingsLink {
    const gui::MLNode* from = nullptr;
    const gui::MLNode* to = nullptr;   // the Audio Augmentation
    const gui::NodePin* pin = nullptr;  // its Noise or its Rooms pin
};
// In the order of `links`; the pointers are into `nodes`.
std::vector<RecordingsLink> RecordingsLinks(const std::vector<gui::MLNode>& nodes,
                                            const std::vector<gui::NodeLink>& links);
// What feeds `node`'s recordings pin `pin_name`; null when nothing does.
const gui::MLNode* RecordingsInputOf(const gui::MLNode& node, const char* pin_name,
                                     const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);
// `links` without those into a recordings pin: the ways the run's rows go.
std::vector<gui::NodeLink> LinksOfRows(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);
// The Data Inputs that feed recordings pins and nothing else.
std::unordered_set<int> RecordingsInputIds(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links);

// Data Input nodes Train loads before it compiles (a reopened project keeps
// the settings, not the loaded data): they name a file or folder, feed one
// of `readers` (empty: the graph's Data Loaders, which training reads; a
// cross-validation of a graph that trains nothing reads its Data Split's
// training rows, given as the node that feeds them) or a recordings pin,
// and `is_loaded` says their dataset_name is not loaded (an empty name is
// not loaded). HDF5 file sources follow the same rule.
std::vector<int> CollectDataInputsToLoad(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::function<bool(const std::string& dataset_name)>& is_loaded,
    std::vector<int> readers = {});

// Gives `to` the Data Inputs' settings as `from` has them (the same nodes, by
// id). A load names its dataset anew, so a graph kept from before the load
// still asks for a dataset nothing has.
void TakeDataInputs(const std::vector<gui::MLNode>& from, std::vector<gui::MLNode>& to);

} // namespace cyxwiz
