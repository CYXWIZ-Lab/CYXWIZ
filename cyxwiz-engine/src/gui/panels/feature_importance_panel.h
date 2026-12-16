#pragma once

#include "feature_importance_run.h"
#include "../dataset_source.h"
#include <imgui.h>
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

private:
    void RenderToolbar();
    void RenderModel(bool has_model, const ActiveModelInfo& info, size_t layers);
    // Once per picked dataset: the model's label column becomes the target.
    void SuggestTarget(const std::string& label_column);
    void RenderDataSelector();
    // layer_stack: the active model is a layer stack (Weight-Based reads its
    // first layer; a graph with branches has more than one first layer).
    void RenderConfiguration(bool has_model, bool layer_stack);
    void RenderLoadingIndicator();
    void RenderResults();
    void RenderImportanceChart();
    void RenderRankingTable();
    void RenderExportOptions();

    void RunImportanceAnalysis();
    struct Inputs {
        std::vector<std::vector<double>> rows;
        std::vector<double> targets;
        std::vector<std::string> names;
    };
    Inputs PrepareData(const ActiveModelInfo& info) const;

    bool visible_ = false;

    // Model: TrainingManager's active model, read each frame.
    std::function<void()> load_checkpoint_;

    // Dataset
    ui::DatasetSource source_;  // the picked dataset (Data Input or a node result)
    std::shared_ptr<DataTable> current_table_;
    std::vector<std::string> feature_columns_;
    std::vector<size_t> numeric_columns_;  // table index for each feature in the picker
    std::vector<int> selected_features_;
    int target_column_ = -1;
    bool target_suggested_ = false;  // the model's label column was offered for this dataset

    // Configuration
    int method_ = 0;  // 0=Permutation, 1=Drop-Column, 2=Weight
    int n_repeats_ = 10;
    int scoring_method_ = 0;  // 0=Accuracy, 1=MSE

    std::atomic<int> progress_feature_{0};
    std::atomic<int> total_features_{0};
    // Destroy the async job before its progress counters.
    FeatureImportanceRun run_;

    // Export
    char export_path_[256] = "";
};

} // namespace cyxwiz
