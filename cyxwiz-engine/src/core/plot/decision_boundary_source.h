#pragma once

// The decision boundary of the Engine's fitted classifiers (TOFIX134,
// decision boundary slice S1): the model file a classic trainer saved (SVM,
// KNN, Logistic Regression, Naive Bayes, Decision Tree, Random Forest,
// Gradient Boosting) as a BoundaryModel, the rows of a table in the model's
// feature order, and the plot prepared from both. Backend-linked: the models
// predict and the PCA runs on the device (ArrayFire), off the UI thread.

#include "decision_boundary.h"
#include "plot_model.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz::plot {

// A network trained in the Engine, ready to draw (neural_boundary_source.h):
// the model, its training rows (a sample) and the rows of its last Run Test,
// or why not (`problem`; `busy`: another job has the model, the Plot window
// asks again shortly). `hold` keeps the
// model's claim while the plot is built.
struct TrainedBoundary {
    BoundaryModel model;
    BoundaryRows fit, test;
    std::shared_ptr<void> hold;
    std::string problem;
    bool busy = false;
};

// What the Plot node's lane hands the window for a trainer's Model pin, or
// for a network's output layer (`trained`).
struct BoundarySource {
    std::string model_path;                   // the fitted model's file (the run's artifact)
    std::string model_node;                   // the trainer's name
    std::string target_column;                // the trainer's target column ("" when unknown)
    std::shared_ptr<arrow::Table> fit_rows;   // the rows it was fitted on (the trainer's result)
    std::shared_ptr<arrow::Table> test_rows;  // the rows a Classic Model Predictor ran it on (null: none)
    // The rows each result holds when only a sample of them was read (a
    // result kept on disk is read as an even sample); 0: as read.
    int64_t fit_rows_total = 0, test_rows_total = 0;
    std::string test_node;                    // that predictor's name
    std::string test_prediction_column;       // its prediction column (with target_column: the confusion matrix)
    std::string test_dataset;                 // its result's registry name (to open in Data Studio)
    bool image_data = false;                  // the rows come from images
    // Steps that fit on the training rows before the model (TOFIX253 1.6).
    // With `real_units` the rows are read before them (fit_raw_rows,
    // test_raw_rows) and every grid point goes through the steps with their
    // saved values before the model: the axes read real units. `to_model`
    // sets the steps up once for a drawing (given the model's features and
    // the rows before the steps) and gives the function that takes rows
    // through them; empty with `error` (a clause) when they cannot be set up,
    // and the axes are then scaled. Without, the axes show the values the
    // model sees, labelled scaled, and `scaled_reason` says why ("PCA cannot
    // be undone exactly").
    // A network (`trained`): the data steps that ran before training, whose
    // output table its rows are read from ("Standard Scaler, then SQL").
    std::string before_model;                 // "Standard Scaler, fitted on the training rows" ("": none)
    std::string steps_word;                   // "the scaler", "the steps"
    bool real_units = false;
    std::string scaled_reason;
    std::shared_ptr<arrow::Table> fit_raw_rows, test_raw_rows;
    int64_t fit_raw_rows_total = 0, test_raw_rows_total = 0;  // as fit_rows_total, for these
    using ToModel = std::function<bool(const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& error)>;
    std::function<ToModel(const std::vector<std::string>& features, const arrow::Table& raw_rows, std::string& error)>
        to_model;
    // A network trained in the Engine (TOFIX134 slice S2): loads the model and
    // its rows on the worker that draws (claim, device), until `stop` says to
    // end (the window closes); set instead of model_path. test_rows is then
    // the last Run Test's table (for the confusion matrix and Open the test
    // results only).
    std::function<TrainedBoundary(const std::function<bool()>& stop)> trained;
};

// Loads a classic or tree model file. False with `problem` in words when it
// is not a classifier the plot can run (a regressor, an unknown file).
bool LoadBoundaryModel(const std::string& path, const std::string& node_name, BoundaryModel& model, bool& numeric_labels,
                       std::string& problem);

// The rows of `table` in the model's feature order, with their class from
// `target` (numbers match numeric labels by value, text by name). Rows with
// a missing feature are left out. `problem` is set when a feature column is
// missing or is not numbers.
BoundaryRows ReadBoundaryRows(const arrow::Table& table, const BoundaryModel& model, const std::string& target,
                              bool numeric_labels, std::string& problem);

// The backend's PCA (DimensionalityReduction::ComputePCA) on rows already scaled.
BoundaryPcaFit BackendPca();

// The calling thread's compute backend and device, to use on a worker thread
// (ArrayFire's are per thread).
std::function<void()> CaptureComputeDevice();

// The plot: the map, or the reason there is none (`problem`). Runs the model
// many times: call it off the UI thread.
Prepared PrepareDecisionBoundary(const PlotSpec& spec, const BoundarySource& source, const BoundarySettings& settings,
                                 const std::function<bool()>& stop = {});

}  // namespace cyxwiz::plot
