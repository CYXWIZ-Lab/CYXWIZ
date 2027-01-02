#pragma once

#include "node_editor.h"
#include <nlohmann/json.hpp>

namespace gui::detail {
// Visual composition persistence only; this does not lower subgraphs for execution.
void WriteEditorGraphContent(nlohmann::json& document,
    const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
    const std::vector<SubgraphData>& subgraphs, const std::map<int, ImVec2>& positions);
nlohmann::json FlattenSubgraphDocument(const nlohmann::json& document);
void RestoreSubgraphPins(const nlohmann::json& document,
    std::vector<MLNode>& nodes, int& next_pin_id);
std::vector<SubgraphData> RestoreSubgraphContents(const nlohmann::json& document,
    std::vector<MLNode>& nodes, std::vector<NodeLink>& links);
// Expanded nodes are the editable version; refresh the stored copy before collapse.
void CaptureExpandedSubgraph(SubgraphData& data,
    const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links);
// A pin inside an expanded subgraph that was one of its boundary's went (a Data
// Loader's list of pins changed): the wrapper's pin and its links go with it,
// or the graph could not be saved. Returns those links, in words.
std::vector<std::string> DropGoneBoundaryPins(std::vector<MLNode>& nodes, std::vector<NodeLink>& links,
    std::vector<SubgraphData>& subgraphs);

// The graph as the Data Pipeline runs it (BuildDataPipelineJson's lowering):
// each Preparation Recipe replaced by its steps, the recipe's links moved to
// their pins (link ids renumbered). The graph as drawn when there are no
// subgraphs, or when a recipe cannot be read (`error` says why).
struct RunGraph {
    std::vector<MLNode> nodes;
    std::vector<NodeLink> links;
};
RunGraph LowerEditorGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
    const std::vector<SubgraphData>& subgraphs, std::string* error = nullptr);
// The model fingerprint (graph_fingerprint.h) of that graph: what training
// keeps with a model, and what a checkpoint load, Run Test, the Plot node and
// the Model window compare it with. One graph for all of them: the Plot node
// reads the lowered graph, so a fingerprint of the graph as drawn never
// matched a graph with a recipe (TOFIX134 S3 item ii).
std::string EditorModelFingerprint(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
    const std::vector<SubgraphData>& subgraphs);
}
