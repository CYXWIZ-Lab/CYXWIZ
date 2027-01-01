#pragma once

// What a node starts with when it is added to a graph, where the graph
// changes the answer (owner decision 2026-12-18, option A). The node's own
// defaults come from the node registry (graph_node_factory.h); this only
// changes the ones that depend on the graph it joins. Saved, pasted and
// duplicated nodes keep their values: only a freshly created node goes
// through here.
//
//   Normalize  - Statistics starts at Per bin when the node reads audio, since
//                Compile refuses From the training rows on audio (it would
//                count each clip's padding); everywhere else it keeps the
//                registry's From the training rows. On a table, Per starts at
//                Each column (owner decision 2026-12-19, gap 20 of TOFIX270):
//                columns in different units each get their own mean and std.

#include "graph_model.h"

#include <vector>

namespace cyxwiz {

// Whether a new Normalize reads audio. When `upstream_node_id` names the node
// that feeds it (a step added after a node), what is upstream of that node
// decides: an audio feature node (Spectrogram, Mel Spectrogram, MFCC, Audio
// Augmentation) or an audio Data Input there means audio; a Data Input of
// another kind there, and none of audio, means not. Otherwise (no upstream
// given, or nothing upstream says) the graph decides as Compile does: the Data
// Input the run trains on (FindTrainingDataInput) is audio, or a table whose
// sounds an audio feature node reads; with none of known kind, the graph has an
// audio feature node.
bool NewNormalizeReadsAudio(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                            int upstream_node_id = -1);

// The table Data Input a new Normalize reads (nullptr: it reads no table's
// feature columns), decided the same way: never with a Text Tokenizer on the
// training path (Compile's rule, TextTokenizerOnTrainingPath); then a table
// Data Input (and no audio, image or text step) upstream of
// `upstream_node_id`, a Data Input of another kind there means not;
// otherwise the Data Input the run trains on, when it is a table. nullptr
// when nothing says (a Data Input not set up yet). Such a Normalize starts
// at Per: Each column, unless TableColumnsOfOneKind.
const gui::MLNode* NewNormalizeTableSource(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links, int upstream_node_id = -1);

// Whether the Data Input's table holds feature columns of one kind
// (ColumnsOfOneKind, normalize_from_training.h), from the bounded, kept
// sample Compile also reads (TableColumnSampleOf, graph_compiler.h; taken
// here when Compile has not yet for a table in memory). A table on disk is
// never read here (the GUI thread): only its profile or the sample the
// canvas's background compile kept. False when nothing can be known (the
// table not loaded, on disk and not looked at yet, or made by steps before
// the Data Split with no current run of them held): such a Normalize starts
// at Each column, and the run start's note says if One value fits.
bool TableColumnsOfOneKind(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                           const gui::MLNode& data_input);

// Applies the graph-dependent defaults above to `node`, just created and not
// yet in `nodes` (or just linked after `upstream_node_id`). Values the caller
// sets afterwards (a request's own parameters, a dialog's choice) still win.
void ApplyNewNodeGraphDefaults(gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                               const std::vector<gui::NodeLink>& links, int upstream_node_id = -1);

}  // namespace cyxwiz
