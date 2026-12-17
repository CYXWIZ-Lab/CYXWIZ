#pragma once

// The decision boundary of a network trained in the Engine (TOFIX134,
// decision boundary slice S2; owner decisions D1-D7): the active model (the
// last one trained in this session or a loaded checkpoint) as a
// BoundaryModel - raw rows through its own Normalize, its forward pass and the
// class as Run Test reads it (model_row_prediction.h) - the rows it was
// trained on as an even sample, and the rows of the last Run Test of this
// same model (the "test_predictions" table, its row_id into the tested
// table). Backend-linked; runs on a worker thread that holds the model's
// claim (active_model_use.h) and its device. MakeNetworkBoundary (slice S3)
// is what the Plot node and the Model window's Decision boundary tab both
// draw: the model's state against the graph, and the source of its plot.

#include "decision_boundary_source.h"
#include "node_result_plan.h"

#include "../executable_model.h"
#include "../graph_compiler.h"

#include <cyxwiz/device.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz::plot {

// Rows of the training data read for ranges, medians and the drawn sample;
// a bigger Train part is read as an even sample of this many. Test rows past
// it are read as an even sample too (the plot says "sample of N").
constexpr size_t kNeuralBoundaryRows = 20000;

// Where a boundary is shown, for the words of a refusal's way out: a Plot
// node points to a Projector node, the Model window to its Projector tab.
enum class BoundaryPlace { PlotNode, ModelWindow };

// Why a trained network gets no boundary, in words ("" when it can have
// one): images (use a Projector), a regressor, sequences or token ids, several
// inputs, metric learning, sparse rows, fewer than two features. `features`
// is the count of its input columns. `to_projector` (optional) is set when
// the words point to a Projector (images, metric learning).
std::string NeuralBoundaryRefusal(const TrainingConfiguration& trained, size_t features, bool sparse_rows = false,
                                  BoundaryPlace place = BoundaryPlace::PlotNode, bool* to_projector = nullptr);

// The configuration a boundary reads rows with: the trained one, its
// Normalize off (the rows are read raw; the model's own Normalize goes with
// the model). `whole`: a supplied Test file, read whole as Run Test reads it
// (TestDatasetScope::EntireProvidedDataset), never split with the training
// ratios.
TrainingConfiguration NeuralBoundaryReadConfig(const TrainingConfiguration& trained, bool whole);

// The rows a drawing read (the training sample, the test rows, the model's
// input names and classes), kept for the next drawing of the same request
// (another grid, shading, X or Y), which then only takes the claim, the
// device and the model. A cache belongs to one request, so to one model and
// one test (MakeNetworkBoundary makes one per source): never share it. The
// rows are read again when a table they came from is no longer the one
// registered under its name (a Data Input applied again, even under the same
// name); a read whose test rows could not be read is not kept.
struct NeuralBoundaryRowsCache {
    std::mutex mutex;
    bool filled = false;
    // The tables read (the training table; the supplied Test file, null when
    // the test was of the training table or there is none), as registered
    // then; not held, so an unloaded table still goes.
    std::weak_ptr<const void> fit_table, test_table;
    BoundaryRows fit, test;
    std::vector<std::string> features, classes;
};

// The network as the plot runs it: rows [n][features] in the model's input
// order, raw (as the table holds them); each row's class and every class's
// probability, as Run Test gives them. Call it on the model's device, with
// the model's claim held.
BoundaryModel NeuralBoundaryModel(std::shared_ptr<IExecutableModel> model, const TrainingConfiguration& trained,
                                  std::vector<std::string> features, std::vector<std::string> classes,
                                  std::string name);

// What the Plot lane hands the loader: the active model and how to reach its rows.
struct TrainedBoundaryRequest {
    std::shared_ptr<IExecutableModel> model;
    TrainingConfiguration trained;                        // as the model keeps it (measured Normalize, decision)
    std::optional<ProcessDeviceSelection> model_device;   // where its weights are
    uint64_t model_serial = 0;                            // ActiveModelInfo::serial
    std::string dataset;                                  // the prepared table it was trained on
    std::string label;                                    // its label column
    std::string model_node;                               // the node the Plot is linked to ("Dense 3")
    std::shared_ptr<arrow::Table> test_predictions;       // the last Run Test's table (null: none)
    bool training_active = false, testing_active = false; // for the claim
    BoundaryPlace place = BoundaryPlace::PlotNode;        // the refusal's words
    std::shared_ptr<NeuralBoundaryRowsCache> rows;        // rows kept between this request's drawings (null: read every time)
};

// Takes the model's claim, switches to its device, reads the rows and gives
// the model: on the worker thread that then builds the plot. The claim stays
// held while the result's `hold` lives. `stop` (optional) is asked between
// the steps and every chunk of rows read: when it says to end, the result has
// no model and the claim is released.
TrainedBoundary LoadTrainedBoundary(const TrainedBoundaryRequest& request, const std::function<bool()>& stop = {});

// What the Plot node and the Model window know of the active model when they
// plan its boundary (TrainingManager's snapshot, the last Run Test, the graph).
struct NetworkBoundaryInputs {
    std::shared_ptr<IExecutableModel> model;               // null: nothing trained
    std::optional<TrainingConfiguration> trained;           // as the model keeps it (none: not trained)
    std::optional<ProcessDeviceSelection> model_device;
    uint64_t serial = 0;
    std::string model_fingerprint;  // the graph it was trained on ("" counts as changed)
    std::string graph_fingerprint;  // the graph it is drawn for (graph_fingerprint.h, recipes lowered)
    std::string dataset, label;     // the prepared table it was trained on, and its label
    std::shared_ptr<arrow::Table> test_predictions;  // the last Run Test's table, of any model (null: none)
    NetworkOutput output;           // the layer drawn and the steps before it (PlanNetworkOutput)
    std::string model_node;         // the node named ("Output layer")
    BoundaryPlace place = BoundaryPlace::PlotNode;
    // Asked when the plot is drawn: the claim waits for them.
    std::function<bool()> training_active, testing_active;
};

// The network's boundary as both places show it. Not `trained`: no model yet
// (`reason` says to train). Else `changed` (the graph changed after it was
// trained: Train again), `tested` (the last Run Test was of this model; else
// the dots are a training sample: Run Test), `refusal` (no boundary for this
// model, in `place`'s words; `to_projector`: the words point to a Projector)
// and the plot's source, whose rows are read on the first drawing and kept.
// `serial` and `test` say what it is of: a caller keeps the source it has
// while they are the same (a new one reads the rows again).
struct NetworkBoundary {
    bool trained = false;
    std::string reason;
    bool changed = false;
    bool tested = false;
    std::string refusal;
    bool to_projector = false;
    std::shared_ptr<BoundarySource> boundary;
    uint64_t serial = 0;
    const arrow::Table* test = nullptr;
};
NetworkBoundary MakeNetworkBoundary(const NetworkBoundaryInputs& inputs);

}  // namespace cyxwiz::plot
