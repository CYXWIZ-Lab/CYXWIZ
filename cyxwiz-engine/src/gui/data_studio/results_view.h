#pragma once

// Data Studio > Results (TOFIX148 job 7; TOFIX129 D4 approved mockup): a
// model's results next to the data, as views picked by chips.
//  - Test: one view of a test (test_view.h): the latest test, a kept test or
//    any table read as a test. It replaced the Test Results window and the
//    Tools > Evaluation windows (TOFIX129 D4).
//  - Cross-validation and Learning curve (folds_view.h): the graph trained
//    again on folds of its data.
//  - Generations: a language model's training-run generation previews, the
//    ones the Training Dashboard also shows (gui/generation_preview_view,
//    TOFIX159 A4).
// Keep as node (TOFIX157) saves the latest test's rows once in the project
// (results/tests) and adds a Data Input reading them and a Test Evaluation
// node; kept tests open from Test's Showing picker.

#include "explore_tab.h"
#include "folds_view.h"
#include "preview_run_refresh.h"
#include "test_view.h"
#include "../generation_preview_view.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class ResultsView {
public:
    enum class View { Test, CrossValidation, LearningCurve, Generations };

    ResultsView();
    void Render();
    // No longer drawn: Test lets go of what it shows pictures with.
    void Leave() { test_.Leave(); }
    // Reads the runs again (the tab was opened).
    void Activate() { run_refresh_.Activate(); }
    void Show(View view) {
        view_ = view;
        view_chosen_ = true;
    }
    TestView& Test() { return test_; }
    // Shared with MainWindow's task, which reports into them.
    std::shared_ptr<FoldsView> CrossValidation() const { return cross_validation_; }
    std::shared_ptr<FoldsView> LearningCurve() const { return learning_curve_; }
    bool IsRunning() const { return test_.IsRunning() || cross_validation_->IsRunning() || learning_curve_->IsRunning(); }
    // The caption reads the last known runs without starting a scan.
    size_t PreviewRunCount();
    int64_t TestRowCount() const;

    // Keep as node: why the latest test cannot be kept now ("" when it can);
    // `graph_open` from Data Studio.
    std::string KeepBlocker(bool graph_open) const;
    // Opens the Keep dialog on the next frame.
    void RequestKeep() {
        keep_requested_ = true;
        Show(View::Test);
    }
    // Adds the Data Input reading the kept file (project-relative) and its
    // Test Evaluation node (DataStudioPanel -> NodeEditor).
    std::function<void(const std::string& path, const std::string& name)> on_keep;
    // The open graph's name (the kept test's default name), and whether a
    // graph is open (Keep needs one).
    std::string graph_name;
    bool graph_open = false;

private:
    void RefreshRuns(PreviewRunRefresh::Demand demand);
    void RenderPreviews();
    void RenderKeepDialog();

    View view_ = View::Test;
    bool view_chosen_ = false;

    TestView test_;
    std::shared_ptr<FoldsView> cross_validation_ = std::make_shared<FoldsView>(FoldsView::Mode::CrossValidation);
    std::shared_ptr<FoldsView> learning_curve_ = std::make_shared<FoldsView>(FoldsView::Mode::LearningCurve);

    struct RunScan {
        std::vector<GenerationPreviewRun> runs;
        std::string error;
        bool ok() const { return error.empty(); }
    };
    ExploreJob<RunScan> run_scan_;
    std::vector<GenerationPreviewRun> runs_;
    PreviewRunRefresh run_refresh_;
    size_t run_ = 0;  // index into runs_
    GenerationPreviewView preview_view_;

    bool keep_requested_ = false;
    char keep_name_[128] = {0};
};

}  // namespace cyxwiz
