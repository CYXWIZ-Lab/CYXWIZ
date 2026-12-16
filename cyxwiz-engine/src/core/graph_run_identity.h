#pragma once

// Who an Engine training run is (TOFIX242 2.6h): the identity its
// checkpoints record and a resume compares (CheckResumePlan), built from the
// graph on the canvas. Pure: the graph and file metadata only.

#include "graph_model.h"
#include "training_checkpoint.h"

#include <string>
#include <vector>

namespace cyxwiz {

// SHA-256 over what the graph trains: every node's id, type, name,
// parameters and extension identity, and every link. Not positions or
// descriptions, nor what a node records about the data it loaded this
// session (data_loaded, loaded_rows ...), nor the Data Loader's run controls: its epochs, batch size and
// gradient accumulation (the plan check names those) and the settings that
// change how a run is watched or kept, not what it computes (validation
// cadence, early stopping, logging, workers, prefetch, checkpoints, Start
// from, generation previews). Moving a node or training longer keeps it;
// changing a layer changes it.
std::string TrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The run's identity: the graph's JSON (kept as graph.cyxgraph), its
// fingerprint, and each Data Input's file (path, bytes, modification time;
// a relative path is the project's). The run id is the run's own (empty).
RunIdentity GraphRunIdentity(const std::string& graph_json, const std::vector<gui::MLNode>& nodes,
                             const std::vector<gui::NodeLink>& links, const std::string& project_root);

}  // namespace cyxwiz
