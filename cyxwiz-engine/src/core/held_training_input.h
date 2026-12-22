#pragma once

// The table the steps before the Data Split made for training, while the
// Engine still holds it and it is still current (TOFIX270 gap 20 follow-up):
// what Compile and the new Normalize default look at when those steps make
// the training table, instead of waiting for the run start.
//
// A run that made it (Execute Pipeline on the canvas, or the steps run for
// a checkpoint test, a Smoke Run or a Plot) keeps its name with what it was
// made from: the settings of the step feeding the Split and of every node
// before it (NodeRunSettingsHash), the tables its Data Inputs held then and
// the table it holds (GraphTableIdentity). It is current while all of those
// are unchanged: an edited step, a reloaded Data Input or a released result
// makes it stale, and nothing is returned.

#include "graph_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// The graph types live in ::gui; ::gui is spelled out so a cyxwiz::gui
// declared by an including header does not hide them.
namespace cyxwiz {

// What a run of the steps feeding the graph's Data Split (TrainingInputFeeder)
// starts from: the settings of that step and every node before it, and the
// table each Data Input before it holds. Taken when the run is asked for, so
// a Data Input applied again while the run goes is not taken for the one it
// read. settings 0 when the graph has no such step.
struct TrainingInputRunStart {
    uint64_t settings = 0;
    std::vector<std::pair<std::string, std::weak_ptr<const void>>> sources;
};
TrainingInputRunStart TrainingInputRunStartOf(const std::vector<::gui::MLNode>& nodes,
                                              const std::vector<::gui::NodeLink>& links);

// After a run that started from `start` made `dataset`. Nothing is kept when
// the graph had no such step, `dataset` is not a loaded table or a Data
// Input before the step held none. Counts as a change of what the column
// check reads (ColumnCheckSourcesChanged) only when what is kept changes:
// the same run's table kept again by the next preview or plot does not.
void KeepTrainingInputTable(const TrainingInputRunStart& start, const std::string& dataset);

// Drops the tables kept for runs whose table or Data Input tables are no
// longer held anywhere (released, unloaded, or replaced by applying the Data
// Input again); true when one was dropped. ColumnCheckSourcesGeneration
// calls it.
bool DropGoneTrainingInputTables();

// The table kept for this graph's steps when it is still current; "" when
// none is.
std::string HeldTrainingInputTable(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links);

}  // namespace cyxwiz
