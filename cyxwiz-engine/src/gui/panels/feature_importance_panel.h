#pragma once

#include "feature_importance_run.h"
#include "../dataset_source.h"
#include <imgui.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <atomic>

namespace cyxwiz {

class DataTable;
class IExecutableModel;
struct ActiveModelInfo;

/**
 * FeatureImportancePanel - Feature Importance Analysis Tool
 *
 * Features:
 * - Permutation importance (model-agnostic)
 * - Drop-column importance
 * - Weight-based importance (first layer)
 * - Horizontal bar chart visualization
 * - Error bars for standard deviation
 * - Feature ranking table
 * - Progress indicator for computation
 * - Export results to CSV
 */
class FeatureImportancePanel {
public:
    FeatureImportancePanel();
    ~FeatureImportancePanel() = default;

    void Render();

    bool IsVisible() const { return visible_; }
    void SetVisible(bool v) { visible_ = v; }
    void Toggle() { visible_ = !visible_; }
    bool* GetVisiblePtr() { return &visible_; }

    // Train > Load Checkpoint for Testing, run from the panel's Load checkpoint button.
    void SetLoadCheckpointCallback(std::function<void()> cb) { load_checkpoint_ = std::move(cb); }

    // Set the dataset for evaluation
    void SetDataset(std::shared_ptr<DataTable> table);

    // The rows a model reads are its inputs by name, in training order, scaled
    // by its own Normalize: the same rows give the same score as Run Test
    // (core/feature_importance_inputs.h).

private:
    void RenderToolbar();
    void RenderModel(bool has_model, const ActiveModelInfo& info, size_t layers);
    // Once per picked dataset: the model's label column becomes the target.
    void SuggestTarget(const std::string& label_column);
    void RenderDataSelector(const std::string& refusal);
    // The active model's inputs by name, worked out again when the model or
    // its training table changes, and while they are not known.
    void RefreshModelInputs(const IExecutableModel* model, const ActiveModelInfo& info);
    // The feature list is the model's inputs, all picked.
    void ResetFeatures();
    // layer_stack: the active model is a layer stack (Weight-Based reads its
    // first layer; a graph with branches has more than one first layer).
    void RenderConfiguration(bool has_model, bool layer_stack, const std::string& refusal);
    void RenderLoadingIndicator();
    void RenderResults();
    void RenderImportanceChart();
    void RenderRankingTable();
    void RenderExportOptions();

    void RunImportanceAnalysis();
    // The rows to measure: every model input per row (raw), the scored
    // inputs' positions among them and their names, the targets.
    struct Inputs {
        std::vector<std::vector<double>> rows;
        std::vector<size_t> scored;
        std::vector<double> targets;
        std::vector<std::string> names;       // the scored inputs
        std::vector<std::string> all_inputs;  // every model input (Weight-Based reads them all)
        size_t skipped_rows = 0;              // rows with a missing input or target
    };
    Inputs PrepareData(const ActiveModelInfo& info) const;

    bool visible_ = false;

    // Model: TrainingManager's active model, read each frame.
    std::function<void()> load_checkpoint_;

    // The model's inputs, by name in training order; empty when not known.
    std::vector<std::string> model_inputs_;
    // What they were worked out for (ModelInputsSource): the model's serial,
    // its training table and that table's schema.
    uint64_t inputs_serial_ = 0;
    std::string inputs_dataset_;
    const void* inputs_schema_ = nullptr;

    // Dataset
    ui::DatasetSource source_;  // the picked dataset (Data Input or a node result)
    std::shared_ptr<DataTable> current_table_;
    std::vector<std::string> feature_columns_;  // the model's inputs
    std::vector<int> selected_features_;        // the ones scored
    int target_column_ = -1;
    bool target_suggested_ = false;  // the model's label column was offered for this dataset

    // Configuration
    int method_ = 0;  // 0=Permutation, 1=Drop-Column, 2=Weight
    int n_repeats_ = 10;
    int scoring_method_ = 0;  // 0=Accuracy, 1=MSE

    size_t result_skipped_rows_ = 0;  // the current result's rows left out

    std::atomic<int> progress_feature_{0};
    std::atomic<int> total_features_{0};
    // Destroy the async job before its progress counters.
    FeatureImportanceRun run_;

    // Export
    char export_path_[256] = "";
};

} // namespace cyxwiz
