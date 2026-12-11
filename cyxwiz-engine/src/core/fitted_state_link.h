#pragma once

// Fitted state as a graph link (TOFIX253). A node that fits values on its
// input (a scaler's mean and scale, Missing Value's fill values, PCA's
// components, a vectorizer's vocabulary) hands them on its State output to a
// copy of it in Transform Only mode, the way a classifier hands its Model to
// a Classic Model Predictor:
//
//   training rows -> Standard Scaler (Fit + Transform) -> ...
//                                  | State
//   test rows -----> Standard Scaler (Transform Only)  -> ...
//
// The State pin sits at index 1: an output in Fit + Transform, an input in
// Transform Only (the node's Mode moves it). State reaches only the State
// input of the same kind of node; rows never reach a State pin. The canvas
// refuses a link that breaks this while it is dragged, Compile and the
// pipeline run refuse a saved one, all with the same words.

#include "graph_model.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Index of the State pin among the node's inputs (Transform Only) or outputs
// (Fit + Transform).
constexpr int kStatePinIndex = 1;

// The nodes that fit values on their input and can apply values fitted
// elsewhere (their Mode: Fit + Transform or Transform Only).
bool IsFitCapableNode(gui::NodeType type);

// The Mode is Transform Only: the node applies fitted values and never fits.
bool IsTransformOnly(const std::map<std::string, std::string>& parameters);

// "Standard Scaler": the node's name in the Nodes panel.
std::string FittingNodeKind(gui::NodeType type);
// What its State carries, in a sentence's words: "mean and scale",
// "vocabulary and its IDF weights" (from its State output's description).
std::string FittedValuesWords(gui::NodeType type);

// Gives a fit-capable node the State pin its Mode calls for: an output in
// Fit + Transform, an input in Transform Only. Returns the ids of the pins it
// removed; their links must go. Other nodes are left as they are.
std::vector<int> SyncFittedStatePins(gui::MLNode& node, int& next_pin_id);

// The node's State input has a link.
bool StateInputLinked(const gui::MLNode& node, const std::vector<gui::NodeLink>& links);

// One end of a link as the State rules see it: the node's type and the type
// of the pin.
struct StateLinkEnd {
    gui::NodeType node_type = gui::NodeType::Unknown;
    gui::PinType pin_type = gui::PinType::Dataset;
};

// The words when a link from `from` (an output) to `to` (an input) breaks the
// State rules; "" when it keeps them (and when neither end is a State pin).
std::string StateLinkRefusal(const StateLinkEnd& from, const StateLinkEnd& to);

// A saved link that breaks the State rules: on the node it reaches.
struct StateLinkIssue {
    int node_id = -1;
    std::string node_name;
    std::string message;
};

// Every link of the graph that breaks the State rules (Compile).
std::vector<StateLinkIssue> CheckFittedStateLinks(const std::vector<gui::MLNode>& nodes,
                                                  const std::vector<gui::NodeLink>& links);

// The fitted values the latest run saved or applied, per fitting node of the
// open graph, whichever run it was: Execute Pipeline, a Plot's own run, the
// steps a training or a test runs. Every pipeline run notes them as its nodes
// finish; Properties reads them. `type` guards against another graph's node
// with the same id: a different kind of node reads nothing.
void NoteLatestFittedState(int node_id, gui::NodeType type, const std::string& path);
std::string LatestFittedState(int node_id, gui::NodeType type);
// The graph is replaced: its node ids start again.
void ForgetLatestFittedStates();

// Each fitting node keeps only its latest values file. A run saves them at
// <artifacts>/preprocessing/<run>/<id>_<name>.cyxstate.json; its folder is
// busy while it runs. When it ends, each file it saved replaces the one
// saved before in this session for the same node (the same artifacts folder
// and file name), which is deleted, with its run folder when that is left
// empty. A file is never deleted while a run in progress wrote it, while
// something holds it (HoldFittedStateFile), or once it is named as a
// Transform Only State file (a path typed or picked) by a run's node or by
// KeepNamedFittedStateFiles; files of earlier sessions are left alone.
// `in_use`: files the run takes from earlier runs (a fitting node's kept
// result, whose Transform Only copies read its file); they count as busy
// until the run ends too. Returns the run for EndFittedStateRun: two runs
// started in the same millisecond share a folder name, never their files.
uint64_t BeginFittedStateRun(const std::string& run_folder, const std::vector<std::string>& in_use);
void EndFittedStateRun(uint64_t run, const std::vector<std::string>& saved, const std::vector<std::string>& named);
// Keeps a saved file while the handle lives (a plot that reads it again
// later); a file replaced meanwhile goes with the last handle.
std::shared_ptr<void> HoldFittedStateFile(const std::string& path);
// Keeps every values file `nodes` name as their State file (a Transform Only
// path typed or picked) for the rest of the session. A run of part of the
// graph (Run step, a Plot's own run) does not see the node that names a
// file, so the editor names the whole graph's files here: as it changes, as
// it loads and before each run.
void KeepNamedFittedStateFiles(const std::vector<gui::MLNode>& nodes);

}  // namespace cyxwiz
