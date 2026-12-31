#pragma once

// The node factory shared by the editor and headless hosts (TOFIX118 P2):
// each node type's pins and default parameters, so a saved graph loads into
// the same nodes, pins and links everywhere.

#include "graph_model.h"

#include <string>
#include <vector>

namespace cyxwiz {
struct DataPin;
struct PinsChange;
}  // namespace cyxwiz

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
// preserved legacy pins for an unmigrated graph. A dataset.v2 Data Loader's
// outputs follow its saved pins (BuildDataLoaderOutputs).
void RebuildDataBoundaryPins(MLNode& node, bool legacy_contract, int& next_pin_id);

// A paired speech set's parts leave by its Data Loader (TOFIX251 251.13b), on
// these pins, in this order, whatever the Data Input's column settings: a
// setting never removes a pin. A part the set lacks is refused by Compile
// when wired.
inline constexpr const char* kPairedSpeechFieldPins[] = {"text", "speaker", "audio", "durations"};
// The saved parameter by which a dataset.v2 Data Loader remembers the parts
// it gives: kPairedSpeechBatchParts for a paired speech set's four parts;
// absent for Data and Labels. Its output pins are built from it on load,
// before links resolve, so they outlive any link or source upstream.
inline constexpr const char* kBatchPartsParameter = "batch_parts";
inline constexpr const char* kPairedSpeechBatchParts = "paired_speech";
bool IsPairedSpeechDataInput(const MLNode& node);
// A saved parameter the node's own pins are built from (the data nodes' pin
// contract and migration mark, a Data Loader's pins and batch_parts): current
// state, though no metadata declares it.
bool IsPinContractParameter(const MLNode& node, const std::string& key);
// A Data Loader of the dataset.v2 contract (its input is the Partitions
// Dataset pin): its pins follow its data. A legacy one keeps its preserved pins.
bool IsDatasetContractDataLoader(const MLNode& node);
// A Data Loader whose pins are the list it saved (cyxwiz::kPinsParameter,
// core/data_parts.h). The list wins over batch_parts, and no source changes it.
bool HasSavedPins(const MLNode& node);
// A Data Loader that gives a paired speech set's parts: its batch_parts, and no
// saved pins.
bool IsPairedSpeechDataLoader(const MLNode& node);
// The Data Input upstream of `node`: the paired speech one when one is, else
// the first in node order; null when none is.
const MLNode* DataInputUpstreamOf(const MLNode& node, const std::vector<MLNode>& nodes,
                                  const std::vector<NodeLink>& links);
// The paired speech Data Input upstream of `node` (a Data Loader's source);
// null when none is. Compile and Properties read it.
const MLNode* PairedSpeechSourceOf(const MLNode& node, const std::vector<MLNode>& nodes,
                                   const std::vector<NodeLink>& links);
// The Data Loaders `data_input` reaches (through a Data Split or straight),
// in node order.
std::vector<const MLNode*> DataLoadersOf(const MLNode& data_input, const std::vector<MLNode>& nodes,
                                         const std::vector<NodeLink>& links);
// Why a Data Loader's pins do not fit its source, in Compile's words, or ""
// when they do: Data and Labels from paired speech, the four parts from a
// Data Input that is not paired speech, or the parts wired with no Data
// Input upstream. Compile refuses it on the Data Loader; its Properties say
// the same. Saved pins are matched column by column instead (WiredPinProblems).
std::string DataLoaderPartsMismatch(const MLNode& loader, const std::vector<MLNode>& nodes,
                                    const std::vector<NodeLink>& links);
// A dataset.v2 Data Loader's outputs: its saved pins; else the four parts of its
// batch_parts, or Data and Labels (also for a list that cannot be read).
// Outputs only, with new ids: its Partitions input and the link into it stay.
void BuildDataLoaderOutputs(MLNode& node, int& next_pin_id);

// For each output of a Data Loader, by position, whether a link leaves it.
std::vector<bool> WiredOutputs(const MLNode& node, const std::vector<NodeLink>& links);
// Gives a Data Loader the pins of `change`, a change of the list its outputs now
// show, and saves the list. A pin keeps its id, and so its links, through the
// position it moved to; a pin that is gone takes its own links and no other.
// Returns those links, named as SyncParameterDrivenPins names them.
std::vector<std::string> ApplyPinsChange(MLNode& loader, const cyxwiz::PinsChange& change,
                                         const std::vector<MLNode>& nodes, std::vector<NodeLink>& links,
                                         int& next_pin_id);

// A pin a parameter-driven sync removed.
struct RemovedPin {
    int id = -1;
    std::string name;
    bool is_input = false;
};

// A SQL step's named table inputs, from its parameters; returns the removed pins.
std::vector<RemovedPin> SyncSqlStepInputPins(MLNode& node, int& next_pin_id);

// Every parameter-driven pin set brought in line, every frame in the editor:
// a SQL step's inputs with its parameters; a Data Loader's outputs with its
// saved pins, by their names (a preset or a reset changed the parameter);
// without saved pins, a dataset.v2 Data Loader's parts
// with the Data Input upstream (paired speech: the four parts; another Data
// Input: Data and Labels; none: unchanged), only while none of its outputs
// is linked: a wired Data Loader keeps its pins and Compile names a mismatch.
// `category_changed`: the Data Input whose category the dialog's Apply just
// changed; every Data Loader it reaches takes its parts even when wired. A
// link on a removed pin is removed and named, one line each:
// "Removed the link 'Loader' text -> 'Embed' Input (link #12): 'Speech' no
// longer gives paired speech". Running it again changes nothing.
struct PinSyncResult {
    bool pins_changed = false;
    std::vector<std::string> removed_links;
};
PinSyncResult SyncParameterDrivenPins(std::vector<MLNode>& nodes, std::vector<NodeLink>& links, int& next_pin_id,
                                      int category_changed = -1);

}  // namespace gui
