#pragma once

// The model fingerprint of a graph (TOFIX134 decision boundary slice S2,
// owner decision D2): what a trained model depends on - every node's id,
// type, name and parameters (and an extension node's type, version and
// code), and every link. Plot and Dashboard nodes (Visualization) and their
// links are left out, and so are node positions: drawing or moving a plot
// does not make a trained model out of date. Any model, data or link change
// does. Stable across runs and sessions; a graph without plots hashes as the
// Engine's graph hash always did, so fingerprints kept with checkpoints still
// match.

#include "graph_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

// A node a trained model does not depend on: a Plot or a Dashboard.
bool IsVisualizationNode(gui::NodeType type);

// FNV-1a 64-bit over the parts above (not a cryptographic use).
uint64_t ModelGraphHash(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The same, as kept with a model (lower-case hex, no leading zeros).
std::string ModelGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

}  // namespace cyxwiz
