#pragma once

// The model fingerprint of a graph (TOFIX134 decision boundary slice S2,
// owner decision D2): what a trained model depends on - every node's id,
// type, name and parameters (and an extension node's type, version and
// code), and every link. Plot and Dashboard nodes (Visualization), a Mel to
// Audio node (Speak only) and their links are left out, and so are node positions and a Data Input's
// "data_loaded" (whether its data is in memory now): drawing or moving a
// plot, or unloading the data, does not make a trained model out of date. Any
// model, data or link change does. Stable across runs and sessions.

#include "graph_model.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// A node a trained model does not depend on: a Plot, a Dashboard or a Mel to
// Audio. A pipeline run has nothing to do at it either.
bool IsOutsideTheModel(gui::NodeType type);

// FNV-1a 64-bit over the parts above (not a cryptographic use).
uint64_t ModelGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// Only for Studio replay. Keep model, checkpoint and run revisions unchanged.
uint64_t StudioReplayRevision(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The same, as kept with a model (lower-case hex, no leading zeros).
std::string ModelGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// ModelGraphHash over an editor's whole graph: the canvas's nodes and links,
// then every subgraph's own. A collapsed recipe keeps its steps apart from
// the canvas's nodes, so an edit of one moves this and not the canvas's hash.
uint64_t EditorGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const std::vector<gui::SubgraphData>& subgraphs);

// What one pipeline step's run depends on: ModelGraphHash over the node, every
// node upstream of it and their links, and the graph's Data Splits (their
// ratios and seed pick a step's Train rows). A node's last run is out of date
// when this differs from its value when the run was asked. 0 for a node not in
// the graph.
uint64_t NodeRunSettingsHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int node_id);

// Snapshot a submitted group using one ordering and reverse index. Includes
// supplied validation/test inputs for steps that read the training source.
// Other entries in settings belong to earlier, partial runs.
void SnapshotNodeRunSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                             const std::vector<int>& ids, std::map<int, uint64_t>& settings);

}  // namespace cyxwiz
