#pragma once

// Data Studio > Results > Test (TOFIX129 D4, approved mockup boards 1-5): one
// view of a test, which was the Test Results window (TOFIX129 B5, TOFIX157)
// and the Confusion Matrix, ROC / AUC and PR Curve windows. It shows the
// latest test, a kept test (results/tests), or any table read as a test (a
// true column, a predicted column and the scores). The figures come from the
// test code every other place uses (test_predictions, MetricsFromColumns,
// FinishClassifierMetrics, the device ROC / PR) through
// core/test_results_presentation; this file only draws them.
//
// Sections: Overview, Confusion matrix, Classes, Errors (the mistakes by pair,
// the most confident ones with their inputs, TOFIX129 D11), Curves,
// Threshold (the positive class by name, a typed threshold, picked by Best
// F1, a recall target or the cost of each error, precision / recall / F1 by
// threshold; a confidence floor for several classes), Calibration
// (reliability before and after a temperature, Platt or isotonic fit),
// Predictions, Plots
// (regression), Errors of rows that have one each (row_errors_view.h), By
// column value, Comparison. Export CSV / JSON, Keep as node,
// Clear (asks first), Run test again.

#include "explore_tab.h"
#include "row_errors_view.h"
#include "test_errors_by_value.h"
#include "test_table_selection.h"
#include "../../core/cross_validation_presentation.h"
#include "../../core/kept_tests.h"
#include "../../core/test_executor.h"
#include "../../core/test_results_export.h"
#include "../../core/test_predictions_metrics.h"
#include "../../core/test_results_presentation.h"
#include "../../core/threshold_calibration.h"

#include <imgui.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

// A status tone's colour (the headline, chips, changes).
ImVec4 TestToneColour(test_report::Tone tone);

class TestView {
public:
    ~TestView();
    // A finished test (any thread). A failed run shows its message and keeps
    // the last successful results; it never becomes the run compared against.
    // A matching manager snapshot keeps the row buffers alive without copying them.
    // `rows` reads the test's rows again, for Errors.
    void SetResults(const TestingMetrics& results, std::shared_ptr<const TestingMetrics> snapshot = {},
                    std::shared_ptr<TestedRows> rows = nullptr);
    bool HasResults() const;
    // The latest successful test's main score: accuracy, MAE (regression)
    // or the C-index (time to event), with its kind.
    std::optional<folds_view::SingleTest> LatestScore() const;
    // What to show: the latest test on its Comparison section (Train > Test >
    // Compare test results), or A table... (Tools > Evaluation with no test yet).
    void ShowComparison();
    void ShowTable();
    // Train > Test > Export test report: the shown run as JSON (a Save dialog).
    // False when nothing is shown.
    bool ExportReport();
    // A line under the buttons (Keep as node's outcome).
    void SetNote(const std::string& text, bool failed) {
        std::lock_guard<std::mutex> lock(mutex_);
        note_ = text;
        note_failed_ = failed;
    }

    void Render();
    // The view left the screen.
    void Leave() { row_errors_.Leave(); }
    bool IsRunning() const {
        return kept_list_.Running() || kept_job_.Running() || table_job_.Running() || by_value_.IsRunning() ||
               regression_order_.Running();
    }

    std::function<void()> run_test;             // "Run test again"
    std::function<void()> keep;                 // "Keep as node..." (Results' dialog)
    std::function<std::string()> keep_blocker;  // why the latest test cannot be kept ("" when it can)
    std::function<void(int)> explain_sample;    // opens a test sample in the Model window's Explain
    std::function<void()> open_decision_boundary;  // "Decision boundary": the Model window's tab
    // The model's kept threshold / calibration (TOFIX129 D11): what it is now
    // (nullopt without a trained model), and keep a part of it ("" when kept,
    // else why not; neither part: forget it).
    std::function<std::optional<ModelDecision>()> kept_decision;
    std::function<std::string(const ModelDecision&, bool threshold, bool calibration)> keep_decision;

private:
    enum class Source { Latest, Kept, Table };
    struct KeptList {
        std::vector<KeptTest> tests;
        std::string error;
        bool ok() const { return error.empty(); }
    };
    struct TableAnswer {
        TestingMetrics metrics;
        int64_t left_out = 0;
        std::string error;
        bool ok() const { return error.empty(); }
    };

    struct RankedRows {
        std::vector<int> order;
        std::string error;
        bool ok() const { return !order.empty() && error.empty(); }
    };
    std::shared_ptr<const TestingMetrics> Shown() const;
    void LoadKept(const KeptTest& test, const std::string& root);  // with mutex_ held
    void Rebuild();
    void RenderSource();
    void RenderTableChoices();
    void RenderHeader(const TestingMetrics& m);
    void RenderOverview();
    void RenderPairScores();
    void RenderMatrix();
    void RenderClasses();
    void RenderPositiveClass(const TestingMetrics& m);
    bool EnsureCurves(const TestingMetrics& m);
    void RenderCurves(const TestingMetrics& m);
    void RenderThreshold(const TestingMetrics& m);
    void RenderPredictions(const TestingMetrics& m);
    void RenderErrors(const TestingMetrics& m);
    void RenderConfidenceFloor(const TestingMetrics& m);
    void RenderCalibration(const TestingMetrics& m);
    // The kept decision's line and Forget, under Threshold and Calibration.
    void RenderKeptDecision(const TestingMetrics& m);
    void ReleaseThumbnails();
    void RenderRowErrors(const TestingMetrics& m);
    void ResetRegressionOrder();
    bool PrepareRegressionOrder(size_t samples);
    void RenderRegressionRows(const TestingMetrics& m);
    void RenderRegressionPlots(const TestingMetrics& m);
    void RenderComparison();
    void RenderFooter(const TestingMetrics& m);
    void Export(bool json);
    void RenderExportPredictions(const TestingMetrics& m);
    void ExportPredictions(const TestingMetrics& m);
    // Forgets the read IDs, so the next frame reads them again.
    void ResetExportIds();

    mutable std::mutex mutex_;  // results_ / comparison_ / failure_ (SetResults may come from another thread)
    std::shared_ptr<const TestingMetrics> results_;
    std::shared_ptr<TestedRows> results_rows_;
    test_report::Comparison comparison_;
    std::string failure_;      // the latest run failed: why
    bool dirty_ = true;

    Source source_ = Source::Latest;
    ExploreJob<KeptList> kept_list_;
    ExploreJob<TableAnswer> kept_job_;
    std::shared_ptr<const TableAnswer> kept_answer_;
    std::string kept_name_, kept_path_, kept_root_, kept_display_path_;

    // A table read as a test.
    std::string table_name_;
    TestTableSelection table_selection_;
    ExploreJob<TableAnswer> table_job_;
    std::shared_ptr<const TableAnswer> table_answer_;

    // The shown run, drawn.
    uint64_t shown_version_ = 0;  // changes whenever the shown run does
    test_report::View view_;
    ExploreJob<RankedRows> regression_order_;
    bool ranking_requested_ = false;
    bool row_errors_loaded_ = false;  // built on first visit to By column value
    ErrorsByValueView by_value_;
    bool select_comparison_ = false;
    RowErrorsView row_errors_;  // Errors, of rows that have one each
    int row_shown_ = -1;        // the row Errors showed in Predictions
    bool go_to_row_ = false;    // opens Predictions there

    char filter_[256] = {0};
    test_report::ClassSort sort_by_ = test_report::ClassSort::Name;
    bool sort_ascending_ = true;
    int matrix_mode_ = 0;       // 0 counts, 1 share of each true class
    int predictions_mode_ = 0;  // 0 all, 1 only mistakes (regression: largest errors first)
    int regression_rows_mode_ = 0;
    int plot_ = 0;              // 0 predicted vs actual, 1 residuals vs predicted, 2 residual histogram

    // The positive class's curves and threshold.
    int positive_ = -1;  // -1: class 1 of two, class 0 of more
    double threshold_ = 0.5;
    double recall_target_ = 0.9;
    double cost_fp_ = 1.0, cost_fn_ = 1.0;
    double floor_ = 0.9;
    // Calibration of the shown run.
    int calibration_method_ = 0;  // yes / no: 0 Platt, 1 isotonic, 2 temperature
    int calibration_view_ = 1;    // 0 before, 1 after
    test_report::CalibrationReport calibration_;
    std::string calibration_key_;
    std::string keep_message_;
    bool keep_failed_ = false;
    std::string curves_key_;
    ClassCurves curves_;
    std::string curves_error_;

    // Regression plots (first target), rebuilt with the shown run.
    uint64_t plotted_version_ = UINT64_MAX;
    std::vector<double> truth_, predicted_, residuals_;
    std::vector<int64_t> bins_;
    double bins_lo_ = 0.0, bins_hi_ = 0.0, plot_bias_ = 0.0;

    std::string note_;
    bool note_failed_ = false;

    // Export predictions (TOFIX269 269.4): one "<id>,prediction" line per
    // test row; the IDs are read from the tested table by a task.
    struct RowIds {
        std::string error;
        bool ok() const { return error.empty(); }
        std::vector<std::string> ids;
        size_t missing = 0;  // ids with no value, counted once when read
    };
    uint64_t export_version_ = UINT64_MAX;  // the shown run the choices below are for
    std::vector<std::string> export_columns_;
    std::string export_id_column_;           // "": the dataset row (from 1)
    // The ones the user picked, by tested table, kept for that table's next
    // tests in this project.
    std::map<std::string, std::string> export_id_picked_;
    std::string export_picked_project_;
    RowPrediction export_kind_ = RowPrediction::Value;
    ExploreJob<RowIds> export_ids_;
    std::string export_ids_key_;             // the key export_ids_ was last asked for ("" after a Reset)

    // Errors.
    int errors_pair_ = -1;                  // a (true, predicted) pair picked, or -1 for all
    std::string errors_message_;
    std::map<int, unsigned int> thumbnails_;  // sample -> texture of its kept input
    uint64_t thumbnails_version_ = 0;
};

}  // namespace cyxwiz
