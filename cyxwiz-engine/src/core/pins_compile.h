#pragma once

// A graph whose Data Loader gives its rows in parts, at Compile (TOFIX222):
// what each wired pin is for is what its wires reach, the model (an input) or a
// loss's targets (an answer), never its name, its place or its type.
//
// A saved list of pins that is the number columns and the label is read as Data
// and Labels always were (the table batchers keep their columns on the device);
// every other list gives each wired pin as a part of the batch
// (TrainingConfiguration::fields, read by pins_batcher.h).

#include "graph_compiler.h"
#include "run_pins.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cyxwiz {

// What Compile says a node is.
struct GraphKinds {
    std::function<bool(const gui::MLNode&)> model;     // a layer, an activation, a merge ...
    std::function<bool(const gui::MLNode&)> loss;
    std::function<bool(const gui::MLNode&)> training;  // a metric, an optimizer, a loss
};

// Where a pin's wires lead.
struct PinReach {
    bool input = false, target = false;
    std::vector<const gui::MLNode*> readers;  // the model's nodes it reaches first
    std::vector<int> target_losses;           // the losses whose targets it is
    std::vector<const gui::MLNode*> steps;    // the data steps on the way
    std::vector<const gui::MLNode*> metrics;
};
PinReach ReachOfPin(int pin, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    const GraphKinds& kinds);

// Each loss's target part, from what the parts reach. A loss whose prediction
// is made from its own target would learn to copy it: refused, also when
// another part gives the model the same of its `columns` (by part, the ones it
// reads by name).
void BindTargetParts(const std::vector<std::pair<std::string, PinReach>>& parts, const std::vector<std::vector<std::string>>& columns,
                     const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, TrainingConfiguration& config);
// A target whose rows are filled up trains only a loss that reads each row's
// length, and only as numbers.
void CheckPaddedTargets(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                        TrainingConfiguration& config);

// The run's Data Loader's saved pins.
struct SavedPins {
    LoaderPins loader;
    std::vector<int> ids;     // the node's output pin of each, by position; -1: the node has no such pin
    std::vector<bool> wired;  // by position
    bool named = false;       // each wired pin is a part of the batch; else the batch is Data and Labels
    bool answers_are_labels = true;  // the first loss's targets are the label's
};
// Read once the label and the roles' columns are known (`config`), for a table
// (`schema`; null: not loaded) or a set of files. `makes_data`: the step that
// turns the texts into what the model reads (null: none). What cannot be used is
// refused on the node; for Data and Labels the columns the list leaves out join
// the excluded ones.
SavedPins ReadSavedPins(const std::vector<gui::NodeLink>& links, const gui::MLNode& data_input,
                        const gui::MLNode& loader, const gui::MLNode* first_loss, const gui::MLNode* makes_data,
                        const std::shared_ptr<arrow::Schema>& schema, bool files, TrainingConfiguration& config);

// The pins of recordings with their texts (`loader` saves a list of them),
// each a part of the batch.
SavedPins ReadRecordingPins(const std::vector<gui::NodeLink>& links, const gui::MLNode& loader,
                            TrainingConfiguration& config);
// Those pins against the loaded set's `columns`, beside the ones already
// refused: a wired one reads a column that is there and holds what it reads.
void CheckRecordingPins(const gui::MLNode& loader, const SavedPins& saved, const std::vector<bool>& refused,
                        const RecordingColumns& columns, TrainingConfiguration& config);

// Reads the settings of a step on pictures or on sounds into a configuration, as
// of a set of them; what is wrong with them is an issue there.
using PinStepReader = std::function<void(const gui::MLNode& step, TrainingConfiguration& into)>;

// Named pins: the parts of the batch, their losses, and what one row of each
// is, by output pin, for the shapes of the layers. `training_path_ids`: the
// nodes a run uses; empty: all.
std::map<int, std::vector<size_t>> CompilePins(const SavedPins& saved, const std::vector<gui::MLNode>& nodes,
                                               const std::vector<gui::NodeLink>& links, const gui::MLNode& data_input,
                                               const gui::MLNode& loader, const GraphKinds& kinds,
                                               const std::unordered_set<int>& training_path_ids, const PinStepReader& read_step,
                                               GraphCompiler::Purpose purpose, TrainingConfiguration& config);
// The same pins against the compiled model: its sizes, its layers, its outputs.
void CheckPinsAgainstModel(const gui::MLNode& loader, TrainingConfiguration& config);
// Of `numbers`, the number columns of the run's table, those the pin `part` reads,
// or the one input of a run without such pins.
std::vector<bool> ColumnsOfPart(const TrainingConfiguration& config, const std::string& part, const std::vector<std::string>& numbers);

}  // namespace cyxwiz
