#pragma once

// Cross-validation and learning curves that train the graph (TOFIX129 D4).
// The graph is compiled and its data prepared by Train's own launcher; this
// runner then trains it k times, each time with fresh weights on k-1 folds,
// and scores the fold it did not see. It uses the Engine's training, not a
// copy: each fold's rows go to the training batchers as the supplied
// training and validation tables (BuildResolvedTabularTrainingBatchers), a
// new TrainingExecutor trains them, and TestExecutor scores the fold with the
// test code (accuracy, macro F1, loss; MAE, RMSE, R-squared).
//
// The rows are the prepared table's, less the graph's own test split (read
// from the Engine's test batcher, so they stay unseen). Text labels are
// numbered once over the whole table, so every fold names the classes alike.
// A learning curve trains each fold on shares of its training rows (a seeded
// random subset) and scores both those rows and the fold.
//
// Each fold's rows are marked by the fold plan (cross_validation_folds.h):
// 0 its training rows, 2 the rows it holds out. When the graph has data
// steps before its Data Split, each fold runs them again with its own marks
// (PrepareStepResult with a StepRunOverride), so the steps that learn
// (scalers, Missing Value, encoders, the Cox Model, ...) learn from the
// fold's training rows only (TOFIX272 272.1); otherwise the prepared table in
// memory is marked. The fold's training table goes to training marked (its
// Train batcher reads every row marked 0), the held-out table is scored
// whole.
//
// It never touches TrainingManager: the trained model in use, the Training
// Dashboard's runs and the checkpoints stay as they are.

#include "graph_compiler.h"
#include "training_input_preparation.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

class ArrowDataset;

struct CrossValidationSettings {
    int folds = 5;                     // 2 .. 20
    bool stratified = true;            // classes: keep each fold's class shares
    uint32_t seed = 42;                // folds and learning-curve subsets
    std::vector<double> train_shares;  // empty: cross-validation; else a learning curve over these (0, 1]
    // Given folds (1 .. folds per row of the rows used, in table order) instead
    // of drawing them: a column of fold numbers, or a test's fixed folds.
    std::vector<int> fold_of_row;
};

struct CrossValidationScores {
    double accuracy = 0.0, macro_f1 = 0.0, loss = 0.0;  // classes
    double mae = 0.0, rmse = 0.0, r2 = 0.0;             // numbers
};

// One training: a fold, at a share of its training rows (1 for cross-validation).
struct CrossValidationRun {
    int fold = 0;  // 1-based
    double share = 1.0;
    int64_t train_rows = 0, val_rows = 0;
    CrossValidationScores val;
    CrossValidationScores train;  // learning curve only: the rows it trained on
    int epochs = 0;
    double seconds = 0.0;
};

struct CrossValidationProgress {
    int run = 0, runs = 0;  // 1-based run of all
    int fold = 0, folds = 0;
    double share = 1.0;
    int epoch = 0, epochs = 0;
    bool regression = false;
    std::string waiting{};  // why the fold waits for another training run's GPU, while it does
};

// What one training read, for a look inside a run (tests, the debugger): the
// table it trained on and the one it scored, and how many rows its Train
// batcher served (each epoch) and its scoring read.
struct CrossValidationFoldData {
    int fold = 0;  // 1-based
    double share = 1.0;
    std::shared_ptr<arrow::Table> train;
    std::shared_ptr<arrow::Table> held_out;
    int64_t trained_rows = 0;
    int64_t scored_rows = 0;
};

struct CrossValidationCallbacks {
    std::function<bool()> should_cancel;
    std::function<void(const CrossValidationProgress&)> on_progress;
    std::function<void(const CrossValidationRun&)> on_run;  // each training as it finishes
    std::function<void(const CrossValidationFoldData&)> on_fold_data;  // each training's tables, as it finishes
};

struct CrossValidationOutcome {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    bool regression = false;
    std::string target;                    // the label column
    std::vector<std::string> class_names;  // classes, when text
    int64_t rows = 0;                      // rows used (the table less the graph's test rows)
    int64_t test_rows_left_out = 0;
    int folds = 0;
    std::vector<CrossValidationRun> runs;  // fold order; a learning curve share by share
    double seconds = 0.0;
};

// The graph as it was launched, captured on the UI thread: each fold runs its
// data steps before the Data Split from it, with the project's folders.
struct CrossValidationGraph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    StepRunRoots roots;
};

// `config` is the compiled graph as Train's launcher hands it on (dataset roles
// and label set), `dataset` the prepared table it trains from, `graph` the
// graph it was compiled from (null: the table is folded as it is, for a
// graph without data steps before its Data Split). Blocking: run it on a
// task.
CrossValidationOutcome RunCrossValidation(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                                         const std::string& label_column, int epochs, int batch_size,
                                         const CrossValidationSettings& settings,
                                         const CrossValidationCallbacks& callbacks = {},
                                         const CrossValidationGraph* graph = nullptr);

// The outcome as a table, one row per training: fold, share, train_rows,
// val_rows, the validation scores (classes: val_accuracy, val_macro_f1,
// val_loss; numbers: val_mae, val_rmse, val_r2), for a learning curve the
// training rows' scores (train_...), epochs, seconds. Published when a run
// finishes; the Cross-Validation / Learning Curves node's second pin.
std::shared_ptr<arrow::Table> CrossValidationTable(const CrossValidationOutcome& outcome);

// Mean and (sample) standard deviation of one score over the runs at `share`.
struct ScoreSummary {
    double mean = 0.0, sd = 0.0, low = 0.0, high = 0.0;
    int count = 0;
};
ScoreSummary SummariseRuns(const std::vector<CrossValidationRun>& runs, double share,
                           double (*pick)(const CrossValidationRun&));

}  // namespace cyxwiz
