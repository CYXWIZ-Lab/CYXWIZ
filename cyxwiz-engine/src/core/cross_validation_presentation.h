#pragma once

// Results > Cross-validation and Learning curve (TOFIX129 D4, approved mockup
// boards 6-7; time to event, repeats and the validation part: TOFIX272 272.2,
// approved mockup "Cross-validation view mockup" with M1-M4 and M7): what a
// cross-validation outcome says, in words worked out from its numbers, for
// the views and their tests. Pure data in and out.

#include "cross_validation_runner.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
struct TestingMetrics;
}

namespace cyxwiz::folds_view {

// One line of the fold table: its cells under CrossValidationView::headers.
struct FoldRow {
    std::vector<std::string> cells;
    bool flagged = false;  // its score is far from the others (see note)
};

// The latest test's main score, to set beside the folds' (only when it is
// of the same kind): accuracy, MAE or the C-index.
struct SingleTest {
    CrossValidationTarget kind = CrossValidationTarget::Classes;
    double value = 0.0;
};
std::optional<SingleTest> SingleTestOf(const TestingMetrics& metrics);

struct CrossValidationView {
    CrossValidationTarget kind = CrossValidationTarget::Classes;
    std::string headline;               // "Accuracy 94.6% +- 1.7 over 5 folds", "C-index 0.725 +- 0.023 over 5 folds x 3 repeats"
    std::vector<std::string> pills;     // other scores, range, best epoch, events per fold, time
    std::string sentence;               // what to expect, and the single test beside it
    std::string rows_line;              // "1,275 rows used (781 events); the graph's 225 test rows were left out."
    std::string note;                   // a fold that stands out; a stratum lower in most folds; what folds' fits left out
    // The fold table: headers, the rows the repeat filter shows, and their
    // mean row (it follows the filter). A flagged row's cell `watch_column`
    // is the score that stands out.
    std::vector<std::string> headers;
    std::vector<FoldRow> rows;
    FoldRow mean;
    int watch_column = -1;
    // The leading columns that name the training (Repeat, Fold): they stay
    // in view while a narrow panel scrolls the table sideways.
    int frozen_columns = 1;
    // One bar per training (every repeat), the main score; those outside the
    // filter are dimmed.
    std::vector<double> bars;
    std::vector<bool> bar_shown;
    std::vector<bool> bar_flagged;
    double bars_mean = 0.0;             // over every training
    std::string bars_label;             // "accuracy", "MAE", "C-index"
    bool percent = false;               // bars are fractions shown as %
    // "All repeats", "Repeat 1", ... (empty with one repeat) and the one shown.
    std::vector<std::string> filters;
    int filter = 0;
};

// `single_test`: the latest test's main score, when known. `repeat_filter`:
// 0 every repeat, else the repeat (1-based) the table shows.
CrossValidationView BuildCrossValidationView(const CrossValidationOutcome& outcome,
                                             std::optional<SingleTest> single_test = std::nullopt, int repeat_filter = 0);

enum class CurveScore { Accuracy, MacroF1, Loss, Mae, Rmse, R2 };
// The scores a learning curve can follow: classes or numbers.
std::vector<CurveScore> CurveScores(CrossValidationTarget kind);
const char* CurveScoreName(CurveScore score);

struct CurvePoint {
    double share = 0.0, rows = 0.0;  // rows: mean training rows over the folds
    double train_mean = 0.0, train_sd = 0.0, val_mean = 0.0, val_sd = 0.0;
};

struct LearningCurveView {
    std::string score_name;
    bool percent = false;           // a fraction shown as %
    bool higher_is_better = true;
    std::vector<CurvePoint> points;
    std::vector<std::vector<std::string>> table;  // rows, training, validation, gap
    std::string sentence;           // where validation levels off, or that it still rises
    std::string advice;             // the gap at full size and what would help
};

LearningCurveView BuildLearningCurveView(const CrossValidationOutcome& outcome, CurveScore score);

// Which open graph a run belongs to: the project and the graph's
// replacement count (a load, clear or new graph advances it), so the results
// of one graph never show under another, or after a project switch.
std::string GraphIdentity(const std::string& project_root, uint64_t graph_generation);
// Whether a run made on `run_graph` belongs to the graph open now; a run
// with no known graph ("") belongs to whatever is open.
bool OutcomeBelongs(const std::string& run_graph, const std::string& open_graph);

// A finished run as Data Studio's Results stage and footer name it, as a
// test run does: `stage` "cross-validation: 5 folds x 3 repeats" ("" when it
// failed or was cancelled), `line` "Cross-validation - C-index 0.725 +- 0.023
// over 5 folds - 2 min 41 s" or "Cross-validation failed: ...".
struct FinishedRunLine {
    std::string stage;
    std::string line;
    bool failed = false;     // the footer's error tone
    bool cancelled = false;  // the footer's warning tone
};
FinishedRunLine FinishedRun(const CrossValidationOutcome& outcome, bool learning_curve);

// The time the folds have been running, for ProgressLine: a run starts with
// compiling the graph and preparing its data, which no fold's seconds count,
// so the clock starts at the first fold (the first progress of a run).
// Seconds are any steady clock's.
struct FoldClock {
    std::optional<double> first_fold;
    void Progress(const CrossValidationProgress& progress, double now) {
        if (!first_fold && progress.run >= 1) first_fold = now;
    }
    double InFolds(double now) const { return first_fold ? std::max(0.0, now - *first_fold) : 0.0; }
};

// "Fold 3 of 5 (training rows 50%) - epoch 22 of 40 - about 1 min left";
// with repeats "Repeat 2 of 3 - fold 3 of 5 - ..."; time to event adds the
// running fold's validation C-index ("val C-index 0.731").
// Time left: once a training has finished, from the mean time of the
// finished ones (`finished`, their seconds); before that from the epochs,
// "up to" when early stopping may end the fold before its epochs. `elapsed_seconds`
// counts from the first fold (FoldClock), not from the run's start.
std::string ProgressLine(const CrossValidationProgress& progress, double elapsed_seconds,
                         const std::vector<CrossValidationRun>& finished = {});

// The table of the trainings finished while it runs: headers and one row
// each (accuracy or MAE; time to event its events, best epoch and both
// C-indexes).
struct LiveTable {
    std::vector<std::string> headers;
    std::vector<std::vector<std::string>> rows;
    int frozen_columns = 1;  // Repeat, Fold: kept in view when it scrolls sideways
};
LiveTable BuildLiveTable(const std::vector<CrossValidationRun>& runs, const CrossValidationProgress& progress, bool learning_curve);

// "10%, 25%, 50%, 100%" or "0.1 0.25 0.5 1": the training shares, sorted; false
// with `error` when a value is not above 0 and at most 100% (1).
bool ParseShares(const std::string& text, std::vector<double>& shares, std::string& error);
std::string SharesText(const std::vector<double>& shares);

// Export CSV: the outcome's columns (OutcomeColumns), one row per training,
// then the settings.
std::string OutcomeCsv(const CrossValidationOutcome& outcome);

// What the open graph is cross-validated as, from its nodes (for the
// settings row before a run): the target's kind (a Cox Loss: time to event;
// MSE, L1, Smooth L1 or Huber: numbers; else classes), the Cox Loss's strata
// column, the validation part's share and the Data Split's test share. A
// graph that trains nothing and whose Data Split's rows come through a Cox
// Model is time to event too, `fitted` (FittedModelStepOf: no epochs, so no
// validation part). MainWindow adds the training table's columns and its
// events (time to event), when the table is in memory.
struct GraphTarget {
    CrossValidationTarget kind = CrossValidationTarget::Classes;
    std::string loss_strata_column;
    // The validation part's share of each fold's training rows: the Data
    // Split's validation share of its training and validation rows, as the
    // runner carves it (15 / 85: "18%").
    double validation_share = 0.0;
    double split_test = 0.0;        // the Data Split's test share of all rows
    std::vector<std::string> columns;   // the training table's columns (strata choices)
    std::optional<int64_t> events;      // events among the rows the folds would use
    std::optional<FittedModelStep> fitted;  // the Cox Model the folds fit, for a graph that trains nothing
    // For a graph that trains nothing: the column the folds keep the event
    // shares of, read from the Data Input's table (FittedFoldEventsColumn);
    // "" when the data steps make the event and the Data Input's rows hold no
    // event column of their own. Unset while the table is not loaded (the
    // line then says the shares are kept if the rows hold an event column).
    std::optional<std::string> fold_events_column;
};
GraphTarget GraphTargetOf(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

// Why Run cannot start with these settings (M7), or "": a time-to-event
// graph whose smallest fold would hold fewer than 2 events, from the events
// the folds would use (TooFewEventsReason).
std::string FoldSettingsBlocker(const GraphTarget& target, const CrossValidationSettings& settings);

// "From the graph's node "Cross-Validation": 5 folds x 3 repeats, event
// shares kept, validation part 18% of the training rows, strata variant,
// seed 42. Edit them in the node."
std::string NodeSettingsLine(const std::string& node_name, const CrossValidationSettings& settings, const GraphTarget& target,
                             bool learning_curve);

}  // namespace cyxwiz::folds_view
