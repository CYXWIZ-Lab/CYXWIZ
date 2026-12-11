#pragma once

// The decision boundary of a network trained in the Engine (TOFIX134,
// decision boundary slice S2; owner decisions D1-D7): the active model (the
// last one trained in this session or a loaded checkpoint) as a
// BoundaryModel - raw rows through its own Normalize, its forward pass and the
// class as Run Test reads it (model_row_prediction.h) - the rows it was
// trained on as an even sample, and the rows of the last Run Test of this
// same model (the "test_predictions" table, its row_id into the tested
// table). Backend-linked; runs on a worker thread that holds the model's
// claim (active_model_use.h) and its device.

#include "decision_boundary_source.h"

#include "../executable_model.h"
#include "../graph_compiler.h"

#include <cyxwiz/device.h>

#include <cstdint>
#include <functional>
#include <memory>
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

// Why a trained network gets no boundary, in words ("" when it can have
// one): images (use a Projector), a regressor, sequences or token ids, several
// inputs, metric learning, sparse rows, fewer than two features. `features`
// is the count of its input columns.
std::string NeuralBoundaryRefusal(const TrainingConfiguration& trained, size_t features, bool sparse_rows = false);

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
};

// Takes the model's claim, switches to its device, reads the rows and gives
// the model: on the worker thread that then builds the plot. The claim stays
// held while the result's `hold` lives. `stop` (optional) is asked between
// the steps and every chunk of rows read: when it says to end, the result has
// no model and the claim is released.
TrainedBoundary LoadTrainedBoundary(const TrainedBoundaryRequest& request, const std::function<bool()>& stop = {});

}  // namespace cyxwiz::plot
