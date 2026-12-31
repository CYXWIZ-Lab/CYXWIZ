#pragma once

// Cross-validation and learning curves that train the graph (TOFIX129 D4).
// The graph is compiled and its data prepared by Train's own launcher; this
// runner then trains it k times, each time with fresh weights on k-1 folds,
// and scores the fold it did not see. It uses the Engine's training, not a
// copy: each fold's rows go to the training batchers as the supplied
// training table (BuildResolvedTabularTrainingBatchers), a new
// TrainingExecutor trains them, and TestExecutor scores the fold with the
// test code (accuracy, macro F1, loss; MAE, RMSE, R-squared; the C-index of a
// time-to-event graph).
//
// The rows are the prepared table's, less the graph's own test split (read
// from the Engine's test batcher, so they stay unseen). Text labels are
// numbered once over the whole table, so every fold names the classes alike.
// A learning curve trains each fold on shares of its training rows (a seeded
// random subset) and scores both those rows and the fold.
//
// Each fold's rows are marked by the fold plan (cross_validation_folds.h):
// 0 its training rows, 1 its validation part, 2 the rows it holds out. When
// the graph has data steps before its Data Split, each fold runs them again
// with its own marks (PrepareStepResult with a StepRunOverride), so the steps
// that learn (scalers, Missing Value, encoders, a model step, ...) learn
// from the fold's training rows only (TOFIX272 272.1); otherwise the prepared
// table in memory is marked. The fold's training table goes to training
// marked (its Train batcher reads every row marked 0, its validation batcher
// every row marked 1), the held-out table is scored whole.
//
// A time-to-event graph (Cox Loss; TOFIX272 272.2) keeps each fold's share of
// events, and its validation part (on by default, owner D6) picks the best
// epoch by its C-index; early stopping uses it and the fold is scored with the
// best epoch's weights. Each fold's score is the held-out rows' C-index,
// inside each group of a strata column when there is one. Repeats draw the
// folds again, each with the next seed.
//
// A graph that trains nothing (no loss) and whose Data Split's training rows
// come through a fitted model step (a Cox Model, Gradient Boosting, a Random
// Forest, a Decision Tree: rows -> Cox Model -> Data Split; TOFIX272 272.3,
// TOFIX274 274.2c), or a Combine Predictions made from such steps (274.4b), is
// cross-validated without training (RunFittedModelCrossValidation): each fold
// runs the steps before the Data Split again with its marks, so the model
// steps fit the fold's training rows only, and the fold is scored by the
// answer they give its held-out rows (fitted_model_step.h says which): the
// C-index of a risk, the accuracy and macro F1 of a class label, the MAE,
// RMSE and R-squared of a number. No epochs, so no validation part, and no
// loss: a fitted classifier gives a label, not probabilities.
//
// It never touches TrainingManager: the trained model in use, the Training
// Dashboard's runs and the checkpoints stay as they are.
//
// Train on all rows (TOFIX272 272.4) comes after a finished cross-validation:
// the graph trains once, through Train, on the pool the folds used (its
// training and validation rows together, no validation part) and keeps its
// test rows for Test. MarkAllRows, UseAllRows and PrepareAllRowsSteps give
// that launch its table and settings; a graph that trains nothing fits its
// model steps once on the pool instead (FitFittedModelOnAllRows).

#include "concordance_index.h"
#include "fitted_model_step.h"
#include "graph_compiler.h"
#include "training_input_preparation.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

class ArrowDataset;

// The kind of a compiled graph: a time-to-event target, a continuous one, or
// classes.
CrossValidationTarget CrossValidationTargetOf(const TrainingConfiguration& config);

// Whether each fold carves a validation part from its training rows (the
// rows that pick the best epoch and drive early stopping): by the target
// (on for time to event only, owner D6), or as asked.
enum class ValidationPart { ByTarget, On, Off };
bool UsesValidationPart(ValidationPart part, CrossValidationTarget target);

inline constexpr int kMaxCrossValidationRepeats = 10;

struct CrossValidationSettings {
    int folds = 5;                     // 2 .. 20
    int repeats = 1;                   // 1 .. kMaxCrossValidationRepeats: each draws the folds again (seed + repeat)
    bool stratified = true;            // classes: each fold keeps the class shares; time to event: the event shares
    ValidationPart validation_part = ValidationPart::ByTarget;
    // Time to event: the column whose groups the C-index is scored inside
    // (then averaged). Unset: the Cox Loss's strata column; "": none.
    std::optional<std::string> strata_column;
    uint32_t seed = 42;                // folds and learning-curve subsets
    std::vector<double> train_shares;  // empty: cross-validation; else a learning curve over these (0, 1]
    // Given folds (1 .. folds per row of the rows used, in table order) instead
    // of drawing them: a column of fold numbers, or a test's fixed folds. One
    // repeat only.
    std::vector<int> fold_of_row;
    // With given folds and a validation part: each fold's validation part,
    // as positions (0-based) in the rows used, instead of drawing it (a
    // test's fixed parts). Empty: drawn.
    std::vector<std::vector<int>> validation_rows_of_fold;
};

// "Too few events for 5 folds: the smallest fold would hold 1 event", or ""
// when the smallest fold holds 2 events or more (a fold with fewer has no
// pair to compare, so its C-index is not defined).
std::string TooFewEventsReason(int folds, int64_t smallest_fold_events);

// "Too few events in a validation part: fold 3's would hold 1 event, ...", or
// "" when it holds 2 events or more: the validation part's C-index picks a
// time-to-event fold's best epoch. `repeat` 1-based, named when `repeats` > 1.
std::string TooFewValidationEventsReason(int fold, int repeat, int repeats, int64_t events);

struct CrossValidationScores {
    // Classes. A fitted-model graph has no loss (its step gives a label, not
    // probabilities): the outcome's `fitted` says so, and `loss` is not shown.
    double accuracy = 0.0, macro_f1 = 0.0, loss = 0.0;
    double mae = 0.0, rmse = 0.0, r2 = 0.0;  // numbers
    // Time to event: the C-index (inside each stratum, then their mean, when
    // the run has a strata column), its text, each stratum's, and the events
    // among the rows scored.
    std::optional<double> c_index;
    std::string c_index_text;
    std::vector<StratumConcordance> strata;
    int64_t events = 0;
};

// One training: a fold, at a share of its training rows (1 for cross-validation).
struct CrossValidationRun {
    int fold = 0;    // 1-based
    int repeat = 1;  // 1-based
    double share = 1.0;
    int64_t train_rows = 0;      // the rows it trained on (marked 0)
    int64_t fit_val_rows = 0;    // its validation part (marked 1), 0 without one
    int64_t val_rows = 0;        // the rows it held out and was scored on
    CrossValidationScores val;
    CrossValidationScores train;  // learning curve only: the rows it trained on
    int epochs = 0;               // epochs run (fewer than asked after an early stop)
    // With a validation part: the epoch whose weights were scored, and its
    // validation part's C-index (time to event) or loss.
    int best_epoch = 0;
    std::optional<double> best_val_c_index;
    std::optional<double> best_val_loss;
    double seconds = 0.0;
    // What the fold's fit said of its rows (a fitted-model graph): the columns
    // its Cox Model left out ("left out of the fit, one value in every row:
    // 'flag' (coefficient 0)"), for a blend each Cox Model's under its step's
    // name ("'Risk A': left out of ..."); "" none.
    std::string note;
};

struct CrossValidationProgress {
    int run = 0, runs = 0;  // 1-based run of all
    int fold = 0, folds = 0;
    int repeat = 1, repeats = 1;
    double share = 1.0;
    int epoch = 0, epochs = 0;
    CrossValidationTarget kind = CrossValidationTarget::Classes;
    bool validation_part = false;       // each fold carves a validation part
    bool may_stop_early = false;        // and early stopping may end a fold before its epochs
    std::optional<double> val_c_index;  // time to event: the running fold's validation part's C-index, latest epoch
    std::string waiting{};  // why the fold waits for another training run's GPU, while it does
};

// What one training read, for a look inside a run (tests, the debugger): the
// table it trained on and the one it scored, and how many rows its Train
// batcher served (each epoch) and its scoring read.
struct CrossValidationFoldData {
    int fold = 0;  // 1-based
    int repeat = 1;
    double share = 1.0;
    std::shared_ptr<arrow::Table> train;
    std::shared_ptr<arrow::Table> held_out;
    int64_t trained_rows = 0;
    int64_t scored_rows = 0;
    int64_t validated_rows = 0;  // the validation part's rows its validation batcher served
    std::vector<double> val_c_index_history;  // time to event: the validation part's C-index each epoch (NaN: none)
    int restored_epoch = 0;                   // the best epoch restored before scoring (0: none)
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
    std::string try_note;  // the graph trains on a part of its rows (TryRunNote); empty: on all
    CrossValidationTarget kind = CrossValidationTarget::Classes;
    std::string target;                    // the label column
    std::vector<std::string> class_names;  // classes, when text
    std::string strata_column;             // time to event: the C-index's strata column ("" none)
    int64_t rows = 0;                      // rows used (the table less the graph's test rows)
    int64_t events = 0;                    // time to event: the events among them
    int64_t test_rows_left_out = 0;
    // The graph's test rows are a separate Test input on its Data Split that
    // test_rows_left_out does not count (no data step joined them to the
    // table); test_input_rows: its rows when it is in memory (0 unknown).
    bool test_input = false;
    int64_t test_input_rows = 0;
    // A time series: its own split cuts it in time order (Train on all rows
    // does not apply).
    bool time_series = false;
    int folds = 0;
    int repeats = 1;
    bool validation_part = false;          // each fold carved a validation part
    double validation_share = 0.0;         // of a fold's training rows
    // The folds fitted the graph's model in its data steps (a fitted-model
    // graph): nothing trained, so no epochs, and classes have no loss.
    // `words`: how the texts name that model.
    bool fitted = false;
    FittedModelWords words;
    std::vector<CrossValidationRun> runs;  // repeat by repeat, fold order; a learning curve share by share
    double seconds = 0.0;
    // What each training was given (a graph that trains): the graph's
    // epochs and batch size, and its optimizer with its learning rate
    // ("Adam 0.005"). Train on all rows' card shows them.
    int graph_epochs = 0;
    int batch_size = 0;
    std::string optimizer;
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

// The column whose shares a fitted-model cross-validation's folds keep when
// stratified, read from the Data Input's table. Time to event: the model's
// event column when the table has it, else the Data Input's own Event column
// when it has that (a data step renames the event). Classes: the model's
// target when the table has it, else the Data Input's own label column. Else ""
// (the steps make the column: the folds keep no shares), as for numbers, whose
// folds are never stratified (RunCrossValidation's rule).
std::string FittedFoldSharesColumn(const arrow::Table& table, const FittedModelStep& step, const gui::MLNode& source);

// The one Data Input the steps before `feeder` read (`source`, nullptr when
// none); false with `error` when they read more than one, since the folds
// run them again from one table's rows. A Data Input straight on the Data
// Split's Test pin is not one of them. The folds view reads the same one.
bool OneTrainingSource(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int feeder,
                       const gui::MLNode*& source, std::string& error);

// The part of a fitted-model graph (FittedModelStepOf) its folds read, for
// "the graph changed since this run": the graph without the Data Input on
// the Data Split's Test pin and without that input's link. No fold reads it:
// a fit on all rows loads it (a load can give its dataset another name), and
// a change to it leaves the folds' result standing. None when the folds read
// the whole graph: no such input, or a graph that trains (its launch loads
// and compiles every input).
struct FoldsReadGraph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};
std::optional<FoldsReadGraph> FoldsGraphWithoutTestInput(const std::vector<gui::MLNode>& nodes,
                                                         const std::vector<gui::NodeLink>& links);

// Cross-validates a fitted-model graph (FittedModelStepOf) without training:
// for each fold the steps before the Data Split run again with its marks
// (PrepareStepResult with a StepRunOverride: no prepared-data cache, every
// file under a scratch folder, the project untouched), the model steps fit the
// fold's training rows, and the fold is scored by the answer they give its
// held-out rows. Time to event: the C-index of the risk (inside each group of
// `settings.strata_column` when set; there is no Cox Loss to take one from).
// Classes: accuracy and macro F1 as Test counts them, over the classes of all
// the rows used, so a class the fit never saw is a wrong answer. Numbers: MAE,
// RMSE and R-squared, R-squared NaN when the fold's numbers do not vary. Every
// held-out row is scored: one with no label, number, time, event or answer is
// refused with the count. The rows are the training input's (one Data
// Input, in memory) less the graph's test rows. Refused in words: a graph
// that is not one or whose answer cannot be scored (FittedModelStep::refusal),
// a learning curve, a validation part asked for (On), a strata column for
// classes or numbers, and as RunCrossValidation refuses (folds, repeats, given
// folds, too few events for the folds, a strata column the table lacks).
// Blocking: run it on a task.
CrossValidationOutcome RunFittedModelCrossValidation(const CrossValidationGraph& graph,
                                                     const CrossValidationSettings& settings,
                                                     const CrossValidationCallbacks& callbacks = {});

// The outcome's columns, one value per training, as the published table and
// Export CSV hold them: repeat, fold, share, train_rows, val_rows; with a
// validation part fit_val_rows and best_epoch; the held-out scores (classes:
// val_accuracy, val_macro_f1 and, but for a fitted-model graph, val_loss;
// numbers: val_mae, val_rmse, val_r2;
// time to event: val_events, val_c_index, one val_c_index_<stratum> per
// stratum and, with a validation part, best_val_c_index); for a learning
// curve the training rows' scores (train_...); epochs (not for a fitted-model
// graph: nothing trained), seconds.
struct OutcomeColumn {
    std::string name;
    bool whole = false;  // whole numbers
    std::vector<double> values;  // NaN: none (a stratum a fold had no pair in, the R-squared of one repeated number)
};
std::vector<OutcomeColumn> OutcomeColumns(const CrossValidationOutcome& outcome);

// The outcome as a table of OutcomeColumns. Published when a run finishes;
// the Cross-Validation / Learning Curves node's second pin.
std::shared_ptr<arrow::Table> CrossValidationTable(const CrossValidationOutcome& outcome);

// The table a Train on all rows trains from, one name per launch
// ("train_on_all_rows_3"): in the registry while its model may be the one in
// use (Run Test reads its marks), so a later launch never replaces the table
// an earlier model is tested on.
inline constexpr const char* kAllRowsTablePrefix = "train_on_all_rows";
inline std::string AllRowsTableName(uint64_t launch) {
    return std::string(kAllRowsTablePrefix) + "_" + std::to_string(launch);
}

// Why Train on all rows does not apply to a time series (the runner's
// refusals and the view's disabled button).
inline constexpr const char* kAllRowsTimeSeriesRefusal =
    "a time series is cut in time order by its own split, and training on all rows marks the rows by the shared split "
    "rule: train it with Train";

// A prepared table marked for Train on all rows: every row the graph's split
// puts in Train or Validation marked 0, its test rows 2. A table the pipeline
// run marked keeps its marks (its validation rows join Train); any other is
// marked first by the shared split rule, as training would mark it, so its
// test rows are those Test scores. Refused in words: a time series (cut in
// time order by its own split) and a table not in memory.
struct AllRowsTable {
    std::shared_ptr<arrow::Table> table;
    int64_t train_rows = 0;
    int64_t test_rows = 0;
    std::string error;  // why there is no table ("" when there is)
};
AllRowsTable MarkAllRows(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                         const std::string& label_column);

// The graph's configuration for Train on all rows: `epochs` epochs, no early
// stopping and no best-epoch restore (there is no validation part to pick
// one). The split's shares stay the graph's, so Run Test reads the same
// test rows and compares the same settings.
void UseAllRows(TrainingConfiguration& config, int epochs);

// The graph's data steps before its Data Split run again with the pool
// marked Train (a TrainingSplitPolicy with all_rows), so the steps that learn
// from the Train rows (a mean, a scale, a vocabulary, a Cox Model) learn from
// every row the folds used, never from a test row. No prepared-data cache
// and no file in the project; the table is registered as `table_name` (the
// launch's canvas table; the caller releases it when the launch stops). For
// a graph whose Train prepares its table with data steps; refused in words
// before any step runs for a time series, and when those steps make no table
// in memory. Blocking: run it on a task.
struct AllRowsSteps {
    bool cancelled = false;
    std::string error;  // why there is no table ("" when there is)
    int64_t rows = 0;   // the steps' table's rows (train and test)
};
AllRowsSteps PrepareAllRowsSteps(const TrainingConfiguration& config, const CrossValidationGraph& graph,
                                 const std::string& label_column, const std::string& table_name,
                                 const std::function<bool()>& should_cancel = {});

// A fitted-model graph (FittedModelStepOf) after its cross-validation: its
// data steps run once with the pool marked Train, so the model steps fit every
// row the folds used, and the graph's test rows are scored as a fold's
// held-out rows are (time to event: inside each group of `strata_column`, ""
// none; refused for classes and numbers). Nothing is kept: the fit's files go
// with its scratch folder. Blocking.
struct AllRowsFit {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    CrossValidationTarget kind = CrossValidationTarget::TimeToEvent;
    FittedModelWords words;                  // how the texts name what was fitted
    int64_t rows = 0, events = 0;            // the pool the model steps fitted; its events (time to event)
    int64_t test_rows = 0, test_events = 0;  // the graph's test rows, scored
    std::optional<double> test_c_index;      // time to event: none without test rows or a pair to compare
    std::string test_c_index_text;           // DescribeConcordance
    std::vector<StratumConcordance> strata;
    CrossValidationScores test;  // classes and numbers: the test rows' scores
    std::string note;  // the columns the fit left out ("" none)
    std::shared_ptr<arrow::Table> table;  // the steps' table (tests: the answer of every row)
};
AllRowsFit FitFittedModelOnAllRows(const CrossValidationGraph& graph, const std::string& strata_column,
                                   const std::function<bool()>& should_cancel = {});

// Mean and (sample) standard deviation of one score over the runs at `share`.
struct ScoreSummary {
    double mean = 0.0, sd = 0.0, low = 0.0, high = 0.0;
    int count = 0;
};
ScoreSummary SummariseRuns(const std::vector<CrossValidationRun>& runs, double share,
                           double (*pick)(const CrossValidationRun&));

}  // namespace cyxwiz
