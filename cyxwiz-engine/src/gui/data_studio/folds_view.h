#pragma once

// Data Studio > Results > Cross-validation and Learning curve (TOFIX129 D4,
// approved mockup boards 6-7; time to event, repeats and the validation part:
// TOFIX272 272.2, approved mockup with M1-M4 and M7). One class, two modes:
//  - Cross-validation: the graph trained k times, each fold scored once;
//  - Learning curve: the same over shares of each fold's training rows.
// The settings are typed (folds, repeats, seed, shares), Run asks MainWindow to start
// it through Train's own preparation (it compiles the graph, prepares its data
// and hands the table to core/cross_validation_runner on a task), and the
// outcome is drawn from core/cross_validation_presentation. Progress and the
// folds arrive from the task (any thread).

#include "../../core/cross_validation_presentation.h"
#include "../../core/cross_validation_runner.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class FoldsView {
public:
    enum class Mode { CrossValidation, LearningCurve };
    explicit FoldsView(Mode mode);

    void Render();
    bool IsRunning() const;

    // From the task (any thread).
    void Started();
    void Progress(const CrossValidationProgress& progress);
    void FoldDone(const CrossValidationRun& done);
    void Finished(CrossValidationOutcome outcome);

    // Run: MainWindow starts it on the open graph; Cancel stops it.
    std::function<void(const CrossValidationSettings& settings)> run;
    std::function<void()> cancel;
    // Why Run cannot start now ("" when it can): no graph, Train running.
    std::function<std::string()> run_blocker;
    // The latest test's main score (accuracy, MAE or C-index), for the sentence.
    std::function<std::optional<folds_view::SingleTest>()> single_test;
    // What the open graph is cross-validated as (its target's kind, the Cox
    // Loss's strata column, the split's shares, the table's columns and
    // events), for the settings row.
    std::function<folds_view::GraphTarget()> graph_target;
    // The graph's Cross-Validation / Learning Curves node, when it has one: its
    // settings are what Run uses (edited in the node), or why they are wrong.
    struct GraphNode {
        std::string name;
        CrossValidationSettings settings;
        std::string error;
    };
    std::function<std::optional<GraphNode>()> graph_node;
    // Add to the graph: the node with these settings after the Data Input; a
    // word on what happened.
    std::function<std::string(const CrossValidationSettings& settings)> add_to_graph;
    // The open graph's identity (folds_view::GraphIdentity): a run's results
    // show only while the graph it ran on is open, and are dropped once
    // another graph is loaded, the graph is cleared or the project changes.
    std::function<std::string()> graph_identity;
    // Train on all rows (TOFIX272 272.4): after a finished cross-validation of
    // the open graph, MainWindow trains it once through Train on the rows the
    // folds used, for `epochs` (a graph that trains nothing: its model steps
    // are fitted once on them, its test rows scored inside the run's strata
    // column); "" when it took it, else why not.
    using AllRowsRequest = folds_view::AllRowsRequest;
    std::function<std::string(const AllRowsRequest& request)> train_all_rows;
    // The open graph's model fingerprint: the card's Train waits for a run
    // again once the graph changed since the run.
    std::function<std::string()> graph_fingerprint;
    std::function<void()> open_dashboard;  // the Training Dashboard, shown
    // The card's Cancel while it starts or fits: stops the launch's data
    // steps, its preparation or the fit.
    std::function<void()> cancel_all_rows;
    // From MainWindow (any thread): the model fingerprint of the graph the
    // run being started trains; a Train on all rows that really started
    // (its own training and test rows), or stopped before it did, and why; a
    // fit on all rows that ended.
    void RunFingerprint(std::string fingerprint);
    void AllRowsStarted(int64_t train_rows, int64_t test_rows, int epochs);
    void AllRowsNotStarted(const std::string& why);
    void AllRowsFitted(const AllRowsFit& fit);
    // Train > Cross-validate / Learning curve: Run on the next frame.
    void RequestRun() { run_requested_ = true; }
    bool IsLearningCurve() const { return mode_ == Mode::LearningCurve; }
    // The last finished run as Data Studio's Results stage and footer name
    // it, with the clock time it finished ("HH:MM:SS"); none before a run.
    struct LastRun {
        folds_view::FinishedRunLine words;
        std::string finished_at;       // "HH:MM:SS", shown
        int64_t finished_unix_ms = 0;  // orders it against node runs
    };
    std::optional<LastRun> LastFinished() const;

private:
    CrossValidationSettings Settings();
    void RenderLocked();
    void DropOtherGraphsOutcome();  // under the lock, on the UI thread
    void RenderSettings(bool running);
    void RenderRunning();
    void RenderCrossValidation(const CrossValidationOutcome& o);
    void RenderLearningCurve(const CrossValidationOutcome& o);
    void Export();
    // Train on all rows: its button (last in the buttons row), why it cannot
    // start, and its card.
    void RenderAllRowsButton();
    std::string AllRowsWhy();
    void RenderAllRows();

    Mode mode_;
    // Settings (typed).
    int folds_ = 5;
    int repeats_ = 1;
    int stratified_ = 0;  // 0 yes, 1 no
    int validation_part_ = -1;  // -1 by the target, 0 on, 1 off
    std::optional<std::string> strata_;  // unset: the Cox Loss's; "": none
    int seed_ = 42;
    char shares_text_[128] = "10%, 25%, 50%, 75%, 100%";
    std::string shares_error_;
    int score_ = 0;       // index into CurveScores(kind)
    folds_view::GraphTarget target_;  // read each frame the settings are drawn

    mutable std::mutex mutex_;
    bool running_ = false;
    std::chrono::steady_clock::time_point started_;
    folds_view::FoldClock fold_clock_;  // from the first fold, for the time left
    CrossValidationProgress progress_;
    std::vector<CrossValidationRun> live_;  // folds finished in the running job
    std::optional<CrossValidationOutcome> outcome_;
    uint64_t outcome_version_ = 0;
    std::optional<LastRun> last_run_;
    std::string run_graph_;  // the identity of the graph the last run was started on

    // Drawn from the outcome (rebuilt when it or the score changes).
    uint64_t drawn_version_ = UINT64_MAX;
    int drawn_score_ = -1;
    int repeat_filter_ = 0;  // 0 every repeat, else the repeat the table shows
    int drawn_filter_ = -1;
    folds_view::CrossValidationView cv_;
    folds_view::LearningCurveView curve_;

    std::string note_;
    bool note_failed_ = false;
    // note_ says Add to the graph added the node: it goes when the node,
    // once there, is gone (Ctrl+Z on the canvas, or deleted).
    enum class AddedNode { None, Waiting, Seen };
    AddedNode added_node_ = AddedNode::None;
    std::optional<CrossValidationSettings> pending_run_;  // pressed this frame (called after the lock)
    bool run_requested_ = false;                          // Train menu
    bool pending_cancel_ = false;

    // Train on all rows: the card's words for the outcome shown, its Epochs
    // field, and what became of the last Train (or Fit) pressed.
    enum class AllRowsState { Closed, Open, Starting, Started, Fitting, Ended };
    AllRowsState all_rows_ = AllRowsState::Closed;
    folds_view::AllRowsCard all_rows_card_;
    uint64_t all_rows_card_version_ = UINT64_MAX;
    int all_rows_epochs_ = 1;
    std::string all_rows_line_;
    bool all_rows_failed_ = false;
    std::string run_fingerprint_;               // the graph the last run trained ("" unknown)
    // The same graph with the node Add to the graph put in after the run
    // ("" none): the run stands for both. add_on_run_graph_: Add was pressed
    // on the run's own graph, and its node is not in the graph yet.
    std::string run_fingerprint_with_node_;
    bool add_on_run_graph_ = false;
    std::optional<AllRowsRequest> pending_all_rows_;  // Train pressed this frame (called after the lock)
    bool pending_dashboard_ = false;            // Open Training Dashboard pressed (after the lock)
    bool pending_all_rows_cancel_ = false;      // the card's Cancel pressed (after the lock)
};

}  // namespace cyxwiz
