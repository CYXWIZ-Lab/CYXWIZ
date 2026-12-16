#pragma once

// The node factory shared by the editor and headless hosts (TOFIX118 P2):
// each node type's pins and default parameters, so a saved graph loads into
// the same nodes, pins and links everywhere.

#include "graph_model.h"

#include <string>
#include <vector>

namespace gui {

NodeCategory GetNodeCategoryForType(NodeType type);

// A node with its pins; ids come from (and advance) the two cursors. For
// NodeType::PluginCustom, `name` is the extension type id.
MLNode CreateGraphNode(NodeType type, const std::string& name, int& next_node_id, int& next_pin_id);

// An extension node (TOFIX125) by its type id "<provider_id>:<TypeName>".
// Pins and default parameters come from ExtensionNodeRegistry. When the
// extension is not registered the node is marked extension_missing and gets
// one input and one output.
MLNode CreateExtensionGraphNode(const std::string& type_id, int& next_node_id, int& next_pin_id);

// Data Input / Data Split / Data Loader pins: the dataset.v2 contract, or the
// preserved legacy pins for an unmigrated graph. A dataset.v2 Data Input of
// paired speech has its field pins after Dataset.
void RebuildDataBoundaryPins(MLNode& node, bool legacy_contract, int& next_pin_id);

// A dataset.v2 Data Input of paired speech (file_category "paired_speech")
// gives the set's parts on these pins after Dataset (index 0), in this order,
// whatever its column settings: a setting never removes a pin, only the
// category does. A part the set lacks is refused by Compile when wired.
inline constexpr const char* kPairedSpeechFieldPins[] = {"text", "speaker", "audio", "durations"};
bool IsPairedSpeechDataInput(const MLNode& node);
// The paired speech Data Input upstream of `node` (a Data Loader's source);
// null when none is. Compile and Properties read it.
const MLNode* PairedSpeechSourceOf(const MLNode& node, const std::vector<MLNode>& nodes,
                                   const std::vector<NodeLink>& links);

// A pin a parameter-driven sync removed.
struct RemovedPin {
    int id = -1;
    std::string name;
    bool is_input = false;
};

// A SQL step's named table inputs, from its parameters; returns the removed pins.
std::vector<RemovedPin> SyncSqlStepInputPins(MLNode& node, int& next_pin_id);
// A dataset.v2 Data Input's field pins, from its file_category; returns the
// removed pins (all four when the category leaves paired speech).
std::vector<RemovedPin> SyncDataInputFieldPins(MLNode& node, int& next_pin_id);

// Every parameter-driven pin set (a SQL step's inputs, a Data Input's field
// pins) brought in line with its node's parameters. A link on a removed pin
// is removed and named, one line each:
// "Removed the link 'Speech' text -> 'Embed' Input (link #12): 'Speech' no
// longer gives paired speech".
struct PinSyncResult {
    bool pins_changed = false;
    std::vector<std::string> removed_links;
};
PinSyncResult SyncParameterDrivenPins(std::vector<MLNode>& nodes, std::vector<NodeLink>& links, int& next_pin_id);

}  // namespace gui
