#pragma once

// Who an Engine training run is (TOFIX242 2.6h): the identity its
// checkpoints record and a resume compares (CheckResumePlan), built from the
// graph on the canvas. Pure: the graph and file metadata only.

#include "graph_model.h"
#include "training_checkpoint.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace cyxwiz {

// Read the stored IDs and settings without applying current editor defaults.
// The result is for identity checks only. It is not an executable graph.
bool ReadGraphSnapshot(const std::string& graph_json, std::vector<gui::MLNode>& nodes,
                       std::vector<gui::NodeLink>& links);

// SHA-256 over what the graph trains: every node's id, type, name,
// parameters and extension identity, and every link (its pins by their place
// on their nodes, so an input a node type gains changes no graph that does
// not use it). Not positions or
// descriptions, nor what a node records about the data it loaded this
// session (data_loaded, loaded_rows ...), nor what a Data Input's Apply
// writes without changing what is read (the dataset's registry name, the
// settings at the value their absence means, another kind of data's
// settings, a JSON or Parquet file's CSV settings, json_lines on a .jsonl
// file), nor the data boundary contract the Engine writes when it opens a
// graph: the graph as saved and the same graph after its data loaded are one
// graph. Nor the Data Loader's run controls: its epochs, batch sizes,
// gradient accumulation and Stop after (the plan check names those) and the
// settings that change how a run is watched or kept, not what it computes
// (validation cadence, early stopping, logging, workers, prefetch,
// checkpoints, Start from, generation previews). A setting of
// loader_settings.h counts once it is on. Moving a node or training longer keeps it;
// changing a layer changes it.
std::string TrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// The fingerprint checkpoints saved before 2026-12 recorded: the same, but a
// Data Input's Apply-written settings and the data boundary contract counted,
// and the links' pins by their ids.
std::string EarlierTrainingGraphFingerprint(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links);

// The fingerprint to compare a checkpoint's run with: `recorded` (its
// manifest's), or, when that is an earlier rule's fingerprint of the
// checkpoint's own graph (`graph_json`, its graph.cyxgraph) -- a checkpoint
// saved before the data a Data Input loaded, or the pins' ids, stopped
// counting -- that graph's fingerprint by today's rule. Anything else is
// `recorded` unchanged.
std::string SavedGraphFingerprint(const std::string& recorded, const std::string& graph_json);

// A saved-graph document (a .cyxgraph as CyxWiz Studio writes it) without
// what a data load writes into it about this session, which a run does too
// (Train loads each Data Input it needs first): the load state every node
// records (data_loaded, loaded_rows, memory_bytes, configured, audit_*,
// keys starting with "_"), and for a Data Input what its Apply writes
// without changing what is read (the dataset's registry name, settings at
// the value their absence means, another kind of data's settings) and the
// line it puts under the node, which starts with the node's file, folder or
// CyxCloud file name. A description that starts otherwise is the user's and
// stays. The canvas's unsaved mark compares this, so a run is not an edit;
// the file itself keeps everything. Subgraphs' nodes too.
nlohmann::json WithoutSessionState(nlohmann::json graph_document);

// What differs between two saved-graph texts, in words for a log line, at
// most `max_changes` of them then "and N more": "node 'Normalize'
// parameters/per: \"column\" -> \"global\"", "node 'Dense' pos_x: 300 ->
// 320", "nodes: added node 'Dense 2'". Names why the canvas shows unsaved
// changes when nobody edited it.
std::string GraphDocumentChanges(const std::string& before, const std::string& after, size_t max_changes = 6);

// The run's identity: the graph's JSON (kept as graph.cyxgraph), its
// fingerprint, and each Data Input's file (path, bytes, modification time;
// a relative path is the project's). The run id is the run's own (empty).
RunIdentity GraphRunIdentity(const std::string& graph_json, const std::vector<gui::MLNode>& nodes,
                             const std::vector<gui::NodeLink>& links, const std::string& project_root);

}  // namespace cyxwiz
