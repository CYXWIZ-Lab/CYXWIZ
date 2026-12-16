#include "feature_importance_panel.h"
#include "../../core/label_vocabulary.h"
#include "../../data/data_table.h"
#include "../../core/data_analyzer.h"
#include "../../core/feature_importance_inputs.h"
#include "../../core/graph_training_prep.h"
#include <cyxwiz/sequential.h>
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/training_manager.h"
#include "../../core/test_manager.h"
#include "../../core/active_model_use.h"
#include "../../core/executable_model.h"
#include <cyxwiz/device.h>
#include <imgui.h>
#include <implot.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <filesystem>

namespace cyxwiz {

FeatureImportancePanel::FeatureImportancePanel() {
    std::memset(export_path_, 0, sizeof(export_path_));
}

FeatureImportancePanel::~FeatureImportancePanel() {
    if (compute_thread_ && compute_thread_->joinable()) {
        is_computing_ = false;
        compute_thread_->join();
    }
}

void FeatureImportancePanel::Render() {
    if (!visible_) return;

    ImGui::SetNextWindowSize(ImVec2(900, 700), ImGuiCond_FirstUseEver);

    if (ImGui::Begin(ICON_FA_STAR " Feature Importance###FeatureImportance", &visible_)) {
        RenderToolbar();

        // The active model: the last trained model or a loaded checkpoint, the
        // same one Test and Inference use. A result for another model is stale.
        auto& training = TrainingManager::Instance();
        const auto active = training.GetActiveModelSnapshot();
        const std::shared_ptr<IExecutableModel>& model = active.model;
        const ActiveModelInfo& info = active.info;
        if (info.serial != result_serial_ && !is_computing_.load()) {
            has_result_ = false;
            result_serial_ = 0;
        }
        RefreshModelInputs(model.get(), info);
        // Why the picked table cannot be measured with this model ("" = ready).
        std::string refusal;
        if (model && (current_table_ || method_ == 2)) {
            if (!info.evaluation_config)
                refusal = "The model's training settings are not known: load its checkpoint again";
            else if (method_ == 2)  // Weight-Based reads the weights, not the table's rows
                refusal = model_inputs_.empty() ? ImportanceInputsRefusal(*info.evaluation_config, {}, {}) : "";
            else
                refusal = ImportanceInputsRefusal(*info.evaluation_config, model_inputs_, current_table_->GetHeaders());
        }

        ui::BeginSettingsColumn("feature_importance", 300.0f);
        RenderModel(model != nullptr, info, model ? model->LayerCount() : 0);
        SuggestTarget(info.effective_label_column);
        RenderDataSelector(refusal);
        RenderConfiguration(model != nullptr, !model || model->AsSequentialModel() != nullptr, refusal);
        ui::BeginResultsArea();
        if (is_computing_.load()) {
            RenderLoadingIndicator();
        } else if (has_result_) {
            RenderResults();
        } else if (!model) {
            ui::EmptyState(ICON_FA_STAR, "Nothing to measure yet",
                           "Run training (Train menu) or load a checkpoint. The model then shows here, "
                           "and in Test and Inference.");
        } else {
            ui::EmptyState(ICON_FA_STAR, "No importance yet",
                           "Pick a dataset, the target and the features, then Compute importance.");
        }
        ui::EndResultsArea();
    }
    ImGui::End();
}

void FeatureImportancePanel::RenderToolbar() {
    if (ui::SecondaryButton(ICON_FA_FILE_EXPORT " Export", has_result_, "Compute importance first")) {
        ImGui::OpenPopup("ExportImportance");
    }
    RenderExportOptions();
}

void FeatureImportancePanel::RenderModel(bool has_model, const ActiveModelInfo& info, size_t layers) {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::SettingsSection("Model");
    ui::BeginCard("active_model");
    if (has_model) {
        ImGui::TextColored(t.success, ICON_FA_CIRCLE);
        ImGui::SameLine();
        ImGui::TextUnformatted("Active model");
        std::string origin = "Trained this session";
        if (info.origin == ActiveModelOrigin::LoadedCheckpoint) {
            origin = "Checkpoint " + std::filesystem::path(info.checkpoint_path).filename().string();
        }
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::Text("%s - %zu layers", origin.c_str(), layers);
        ImGui::TextUnformatted("The same model Test and Inference use.");
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    } else {
        ImGui::TextColored(t.pending, ICON_FA_CIRCLE);
        ImGui::SameLine();
        ImGui::TextUnformatted("No active model yet");
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
        ImGui::TextWrapped("Train a graph, or load a checkpoint. Feature Importance measures the active model.");
        ImGui::PopStyleColor();
    }
    ui::EndCard();

    if (ui::SecondaryButton("Load checkpoint...", load_checkpoint_ != nullptr && !is_computing_.load(),
                            "Wait for the computation to finish", ui::ButtonSize::Regular, -FLT_MIN)) {
        load_checkpoint_();
    }
}

void FeatureImportancePanel::RenderDataSelector(const std::string& refusal) {
    ui::SettingsSection("Data");
    source_.Render("importance_dataset", [this](std::shared_ptr<DataTable> table) { SetDataset(std::move(table)); });
    if (!refusal.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().warning);
        ImGui::TextWrapped("%s", refusal.c_str());
        ImGui::PopStyleColor();
    }
    if (!current_table_) return;

    // Feature selection: the model's inputs; the picked ones are scored.
    ui::FieldLabel("Features");
    std::string preview = std::to_string(selected_features_.size()) + " of " + std::to_string(feature_columns_.size()) +
                          " scored";
    const bool opened = ImGui::BeginCombo("##features", preview.c_str());
    ui::Tooltip("The columns the model reads, in its training order. The model always gets all of them, scaled by "
                "its own Normalize as Run Test scales them; the picked ones are scored (shuffled or zeroed one at a "
                "time), the others keep each row's own values.");
    if (opened) {
        for (size_t i = 0; i < feature_columns_.size(); i++) {
            bool is_selected = std::find(selected_features_.begin(), selected_features_.end(),
                                        static_cast<int>(i)) != selected_features_.end();
            if (ImGui::Checkbox(feature_columns_[i].c_str(), &is_selected)) {
                if (is_selected) {
                    selected_features_.push_back(static_cast<int>(i));
                } else {
                    selected_features_.erase(
                        std::remove(selected_features_.begin(), selected_features_.end(), static_cast<int>(i)),
                        selected_features_.end());
                }
                has_result_ = false;
            }
        }
        ImGui::EndCombo();
    }

    // Target column
    const auto& headers = current_table_->GetHeaders();
    std::string target_preview = target_column_ >= 0 && target_column_ < static_cast<int>(headers.size())
        ? headers[target_column_] : "Select...";
    ui::FieldLabel("Target column");
    if (ImGui::BeginCombo("##target", target_preview.c_str())) {
        for (size_t i = 0; i < headers.size(); i++) {
            if (ImGui::Selectable(headers[i].c_str(), target_column_ == static_cast<int>(i))) {
                target_column_ = static_cast<int>(i);
                has_result_ = false;
            }
        }
        ImGui::EndCombo();
    }
    ui::Tooltip("The column the model predicts, read from the picked table. Suggested from the training run.");
}

void FeatureImportancePanel::RenderConfiguration(bool has_model, bool layer_stack, const std::string& refusal) {
    ui::SettingsSection("Method");
    const char* methods[] = {"Permutation Importance", "Drop-Column Importance", "Weight-Based"};
    ui::FieldLabel("Method");
    if (ImGui::Combo("##method", &method_, methods, IM_ARRAYSIZE(methods))) {
        has_result_ = false;
    }

    // Method-specific options
    if (method_ == 0) {
        ui::FieldLabel("Repeats (more = less variance)");
        if (ui::NumberField("##repeats", &n_repeats_, 1, 50, 1, 60.0f,
                            "How many times each scored column is shuffled; the importance is the mean drop")) {
            has_result_ = false;
        }
    }

    // Scoring method (for permutation and drop-column)
    if (method_ < 2) {
        const char* scoring_methods[] = {"Accuracy", "MSE"};
        ui::FieldLabel("Scoring");
        if (ImGui::Combo("##scoring", &scoring_method_, scoring_methods, IM_ARRAYSIZE(scoring_methods))) {
            has_result_ = false;
        }
        ui::Tooltip("Accuracy: the share of rows given the class Run Test gives them (with the model's kept "
                    "threshold). MSE: the mean squared error of the model's outputs, for regression.");
    }

    ImGui::Spacing();
    const char* reason = !has_model                 ? "Needs an active model"
                       : method_ == 2 && !layer_stack
                           ? "Weight-Based reads the first layer; a graph with branches feeds its inputs to several. "
                             "Use Permutation or Drop-Column."
                       : !current_table_            ? "Pick a dataset first"
                       : !refusal.empty()           ? refusal.c_str()
                       : target_column_ < 0         ? "Pick the target column"
                       : selected_features_.empty() ? "Select at least one feature"
                                                    : nullptr;
    if (ui::PrimaryButton("Compute importance", reason == nullptr && !is_computing_.load(), reason,
                          ui::ButtonSize::Regular, -FLT_MIN)) {
        RunImportanceAnalysis();
    }
}

void FeatureImportancePanel::RenderLoadingIndicator() {
    ImGui::Spacing();
    ImGui::Text("%s Computing feature importance...", ICON_FA_SPINNER);

    if (method_ == 0) {
        // Permutation importance progress
        int current = progress_feature_.load();
        int total = total_features_.load();
        if (total > 0) {
            ImGui::Text("Feature: %d / %d", current, total);
            float progress = static_cast<float>(current) / total;
            ImGui::ProgressBar(progress, ImVec2(-1, 0));
        }
    }
}

void FeatureImportancePanel::RenderResults() {
    if (ImGui::BeginTabBar("ImportanceTabs")) {
        if (ImGui::BeginTabItem(ICON_FA_CHART_BAR " Chart")) {
            RenderImportanceChart();
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem(ICON_FA_TABLE " Ranking")) {
            RenderRankingTable();
            ImGui::EndTabItem();
        }

        ImGui::EndTabBar();
    }
}

void FeatureImportancePanel::RenderImportanceChart() {
    std::lock_guard<std::mutex> lock(result_mutex_);

    if (!result_.success) {
        ImGui::TextColored(ui::CurrentTokens().error, "Error: %s", result_.error_message.c_str());
        return;
    }

    ImGui::Text("Method: %s", result_.method.c_str());
    ImGui::Text("Baseline Score: %.4f", result_.baseline_score);
    ui::Tooltip("The model's score on these rows with nothing shuffled or zeroed. With Accuracy it is what Run Test "
                "reports on the same rows.");
    if (skipped_rows_ > 0)
        ImGui::TextColored(ui::CurrentTokens().text_dim, "%zu rows left out: a missing input or target", skipped_rows_);
    ImGui::Spacing();

    // Prepare sorted data for horizontal bar chart
    std::vector<int> sorted_indices = result_.ranking;
    std::vector<double> sorted_importances;
    std::vector<const char*> sorted_names;

    for (int idx : sorted_indices) {
        sorted_importances.push_back(result_.importances[idx]);
        sorted_names.push_back(result_.feature_names[idx].c_str());
    }

    // Horizontal bar chart, most important at the top; the feature names
    // are the axis ticks (labels drawn beside the bars sat on the wrong bars
    // and under the legend).
    if (ImPlot::BeginPlot("Feature Importance", ImVec2(-1, std::max(200.0f, 28.0f * sorted_indices.size())),
                          ImPlotFlags_NoLegend)) {
        ImPlot::SetupAxes("Importance", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);

        std::vector<double> positions(sorted_indices.size());
        for (size_t i = 0; i < positions.size(); i++) {
            positions[i] = static_cast<double>(sorted_indices.size() - 1 - i);
        }
        if (!positions.empty()) {
            ImPlot::SetupAxisTicks(ImAxis_Y1, positions.data(), static_cast<int>(positions.size()), sorted_names.data());
        }
        ImPlot::PlotBars("Importance", sorted_importances.data(), positions.data(),
                         static_cast<int>(sorted_importances.size()), 0.6, ImPlotBarsFlags_Horizontal);

        // Error bars if available
        if (!result_.importances_std.empty() && method_ == 0) {
            std::vector<double> sorted_std;
            for (int idx : sorted_indices) {
                sorted_std.push_back(result_.importances_std[idx]);
            }

            // ImPlot::SetNextErrorBarStyle(ImVec4(1, 0, 0, 1));
            // ImPlot::PlotErrorBarsH() - simplified since ImPlot may not have horizontal error bars
        }

        ImPlot::EndPlot();
    }
}

void FeatureImportancePanel::RenderRankingTable() {
    std::lock_guard<std::mutex> lock(result_mutex_);

    const ui::Tokens& t = ui::CurrentTokens();

    if (!result_.success) {
        ImGui::TextColored(t.error, "Error: %s", result_.error_message.c_str());
        return;
    }

    int n_cols = result_.importances_std.empty() ? 3 : 4;

    if (ImGui::BeginTable("RankingTable", n_cols,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY,
                          ImVec2(0, 400))) {

        ImGui::TableSetupColumn("Rank", ImGuiTableColumnFlags_WidthFixed, 50);
        ImGui::TableSetupColumn("Feature", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Importance", ImGuiTableColumnFlags_WidthFixed, 100);
        if (!result_.importances_std.empty()) {
            ImGui::TableSetupColumn("Std Dev", ImGuiTableColumnFlags_WidthFixed, 80);
        }
        ImGui::TableHeadersRow();

        for (size_t rank = 0; rank < result_.ranking.size(); rank++) {
            int idx = result_.ranking[rank];

            ImGui::TableNextRow();

            // Color based on importance
            float importance = static_cast<float>(result_.importances[idx]);
            ImVec4 color;
            if (importance >= 0.7f) {
                color = t.success;  // high
            } else if (importance >= 0.3f) {
                color = t.warning;  // medium
            } else {
                color = t.caution;  // low
            }

            ImGui::TableNextColumn();
            ImGui::Text("%zu", rank + 1);

            ImGui::TableNextColumn();
            ImGui::Text("%s", result_.feature_names[idx].c_str());

            ImGui::TableNextColumn();
            ImGui::TextColored(color, "%.4f", result_.importances[idx]);

            if (!result_.importances_std.empty()) {
                ImGui::TableNextColumn();
                ImGui::Text("+/- %.4f", result_.importances_std[idx]);
            }
        }

        ImGui::EndTable();
    }

    // Summary
    ImGui::Spacing();
    ImGui::Text("Top 3 Features:");
    for (size_t i = 0; i < std::min(size_t(3), result_.ranking.size()); i++) {
        int idx = result_.ranking[i];
        ImGui::BulletText("%s (%.2f%%)", result_.feature_names[idx].c_str(),
                         result_.importances[idx] * 100);
    }
}

void FeatureImportancePanel::RenderExportOptions() {
    if (ImGui::BeginPopup("ExportImportance")) {
        ImGui::Text("Export Feature Importance");
        ImGui::Separator();

        ImGui::InputText("File Path", export_path_, sizeof(export_path_));

        if (ImGui::Button("Save CSV")) {
            std::lock_guard<std::mutex> lock(result_mutex_);

            std::ofstream file(export_path_);
            if (file) {
                file << "Rank,Feature,Importance";
                if (!result_.importances_std.empty()) {
                    file << ",Std_Dev";
                }
                file << "\n";

                for (size_t rank = 0; rank < result_.ranking.size(); rank++) {
                    int idx = result_.ranking[rank];
                    file << (rank + 1) << "," << result_.feature_names[idx] << ","
                         << result_.importances[idx];
                    if (!result_.importances_std.empty()) {
                        file << "," << result_.importances_std[idx];
                    }
                    file << "\n";
                }

                spdlog::info("Exported feature importance to: {}", export_path_);
            }

            ImGui::CloseCurrentPopup();
        }

        ImGui::EndPopup();
    }
}

void FeatureImportancePanel::SuggestTarget(const std::string& label_column) {
    if (target_suggested_ || !current_table_ || target_column_ >= 0 || label_column.empty()) return;
    target_suggested_ = true;
    const auto& headers = current_table_->GetHeaders();
    const auto header = std::find(headers.begin(), headers.end(), label_column);
    if (header == headers.end()) return;
    target_column_ = static_cast<int>(header - headers.begin());
}

void FeatureImportancePanel::RefreshModelInputs(const IExecutableModel* model, const ActiveModelInfo& info) {
    const std::shared_ptr<arrow::Schema> schema = TabularDatasetSchema(info.effective_dataset_name);
    const ModelInputsSource now{info.serial, info.effective_dataset_name, schema.get()};
    if (!ModelInputsOutOfDate({inputs_serial_, inputs_dataset_, inputs_schema_}, now, !model_inputs_.empty())) return;
    const bool another_model = now.serial != inputs_serial_;
    inputs_serial_ = now.serial;
    inputs_dataset_ = now.dataset;
    inputs_schema_ = now.schema;
    std::vector<std::string> names;
    if (model && info.evaluation_config) {
        const TrainingConfiguration& trained = *info.evaluation_config;
        names = TabularModelInputNames(info.effective_dataset_name, info.effective_label_column, trained);
        // Not this model's inputs when the width differs (a reshaped input).
        if (names.size() != trained.input_size) names.clear();
    }
    // Still the same inputs (looked for again while unknown): the picks stay.
    if (names == model_inputs_ && !another_model) return;
    model_inputs_ = std::move(names);
    ResetFeatures();
}

void FeatureImportancePanel::ResetFeatures() {
    feature_columns_ = model_inputs_;
    selected_features_.clear();
    for (size_t i = 0; i < feature_columns_.size(); ++i) selected_features_.push_back(static_cast<int>(i));
    has_result_ = false;
}

void FeatureImportancePanel::SetDataset(std::shared_ptr<DataTable> table) {
    current_table_ = table;
    selected_features_.clear();
    target_column_ = -1;
    target_suggested_ = false;
    ResetFeatures();
}

void FeatureImportancePanel::PrepareData() {
    inputs_data_.clear();
    y_data_.clear();
    scored_.clear();
    feature_names_.clear();
    skipped_rows_ = 0;
    if (!current_table_ || target_column_ < 0) return;

    // Every model input's column in the table, in the model's order.
    const auto& headers = current_table_->GetHeaders();
    std::vector<size_t> columns;
    for (const auto& name : model_inputs_) {
        const auto header = std::find(headers.begin(), headers.end(), name);
        if (header == headers.end()) return;  // refused before Compute
        columns.push_back(static_cast<size_t>(header - headers.begin()));
    }
    std::vector<int> picked = selected_features_;
    std::sort(picked.begin(), picked.end());
    for (const int i : picked) {
        scored_.push_back(static_cast<size_t>(i));
        feature_names_.push_back(model_inputs_[static_cast<size_t>(i)]);
    }

    // The classes the model's outputs stand for (TOFIX242 2.7f, Q-b2). The
    // analysed column is the active model's label: every cell through the
    // trained run's label policy (texts and renumbered numbers alike).
    // Otherwise texts in the policy's order and numbers as they are.
    const size_t n_rows = current_table_->GetRowCount();
    const size_t target = static_cast<size_t>(target_column_);
    bool text_target = false;
    for (size_t row = 0; row < n_rows && !text_target; row++) {
        text_target = !DataAnalyzer::ToDouble(current_table_->GetCell(row, target)).has_value() &&
                      !current_table_->GetCellAsString(row, target).empty();
    }
    std::vector<std::string> cells(n_rows);
    for (size_t row = 0; row < n_rows; row++) cells[row] = current_table_->GetCellAsString(row, target);
    const ActiveModelInfo info = TrainingManager::Instance().GetActiveModelInfo();
    const bool trained_label =
        info.label_policy && target < headers.size() && headers[target] == info.effective_label_column;
    const std::vector<double> classes =
        AnalysisClassTargets(cells, text_target, trained_label ? info.label_policy.get() : nullptr);

    // Rows with a missing input, or with no class (an empty cell, or a value
    // the trained run does not know), are left out: training refuses them,
    // and they have nothing to score against.
    for (size_t row = 0; row < n_rows; row++) {
        std::vector<double> values(columns.size(), 0.0);
        bool complete = row < classes.size() && !std::isnan(classes[row]);
        for (size_t j = 0; j < columns.size() && complete; j++) {
            const auto value = DataAnalyzer::ToDouble(current_table_->GetCell(row, columns[j]));
            complete = value.has_value();
            values[j] = value.value_or(0.0);
        }
        if (!complete) {
            ++skipped_rows_;
            continue;
        }
        inputs_data_.push_back(std::move(values));
        y_data_.push_back(classes[row]);
    }
}

void FeatureImportancePanel::RunImportanceAnalysis() {
    auto& training = TrainingManager::Instance();
    const auto active = training.GetActiveModelSnapshot();
    std::shared_ptr<IExecutableModel> model = active.model;
    if (is_computing_.load() || !model || !current_table_ || target_column_ < 0) return;
    const std::optional<ProcessDeviceSelection> model_device = active.info.model_device;

    if (compute_thread_ && compute_thread_->joinable()) {
        compute_thread_->join();
    }

    const std::optional<TrainingConfiguration> trained = active.info.evaluation_config;
    if (!trained) return;  // refused before Compute

    PrepareData();

    if (inputs_data_.empty() || y_data_.empty() || scored_.empty()) {
        std::lock_guard<std::mutex> lock(result_mutex_);
        result_ = FeatureImportanceResult{};
        result_.error_message = "No rows to measure: every row has a missing input or target.";
        has_result_ = true;
        result_serial_ = active.info.serial;
        return;
    }
    std::string busy;
    auto use = ActiveModelUse::TryClaim("Feature Importance", training.IsTrainingActive(),
                                        TestManager::Instance().IsTestingActive(), &busy);
    if (!use) {
        std::lock_guard<std::mutex> lock(result_mutex_);
        result_ = FeatureImportanceResult{};
        result_.error_message = busy + "; compute importance when it has finished.";
        has_result_ = true;
        result_serial_ = active.info.serial;
        return;
    }

    is_computing_ = true;
    progress_feature_ = 0;
    total_features_ = static_cast<int>(scored_.size());

    result_serial_ = active.info.serial;
    auto inputs = inputs_data_;
    auto scored = scored_;
    auto y = y_data_;
    auto names = feature_names_;
    auto all_inputs = model_inputs_;
    int method = method_;
    int repeats = n_repeats_;
    std::string scoring = scoring_method_ == 0 ? "accuracy" : "mse";

    compute_thread_ = std::make_unique<std::thread>([this, model, model_device, trained, inputs, scored, y, names,
                                                     all_inputs, method, repeats, scoring, use]() mutable {
        try {
            // A new thread starts on ArrayFire's default backend, which can differ
            // from the one holding the weights (as in the export dialog).
            if (model_device) {
                const auto activation = Device(model_device->type, model_device->device_id).ActivateExact(false);
                if (!activation.success) {
                    std::lock_guard<std::mutex> lock(result_mutex_);
                    result_ = FeatureImportanceResult{};
                    result_.error_message = "Could not switch to the device that holds the model: " +
                                            activation.message;
                    has_result_ = true;
                    use.reset();
                    is_computing_ = false;
                    return;
                }
            }
            FeatureImportanceResult result;
            // Any model (a layer stack or a graph with branches) fed every
            // input, scaled by its Normalize, read as Run Test reads it.
            const auto X = ScoredColumns(inputs, scored);
            const FeatureImportanceAnalyzer::ModelForward forward =
                ImportanceForward(model, *trained, inputs, scored, scoring == "accuracy");

            switch (method) {
                case 0: {
                    // Permutation importance
                    spdlog::info("Computing permutation importance with {} repeats", repeats);

                    auto callback = [this](int current, int total) {
                        progress_feature_ = current;
                        total_features_ = total;
                    };

                    result = FeatureImportanceAnalyzer::ComputePermutationImportance(
                        forward, X, y, names, repeats, scoring, callback);
                    break;
                }

                case 1: {
                    // Drop-column importance
                    spdlog::info("Computing drop-column importance");
                    result = FeatureImportanceAnalyzer::ComputeDropColumnImportance(
                        forward, X, y, names, scoring);
                    break;
                }

                case 2: {
                    // Weight-based importance
                    spdlog::info("Computing weight-based importance");
                    if (SequentialModel* stack = model->AsSequentialModel()) {
                        // The first layer reads every input; the picked ones are shown.
                        result = ScoredImportance(
                            FeatureImportanceAnalyzer::ComputeWeightImportance(*stack, all_inputs), scored);
                    } else {
                        result.success = false;
                        result.error_message = "Weight-Based reads the first layer; a graph with branches feeds its "
                                               "inputs to several. Use Permutation or Drop-Column.";
                    }
                    break;
                }
            }

            {
                std::lock_guard<std::mutex> lock(result_mutex_);
                result_ = std::move(result);
                has_result_ = true;  // a failure shows its words
            }

            if (result_.success && !result_.ranking.empty()) {
                spdlog::info("Feature importance complete. Top feature: {}",
                            result_.feature_names[result_.ranking[0]]);
            } else {
                spdlog::error("Feature importance failed: {}", result_.error_message);
            }

        } catch (const std::exception& e) {
            spdlog::error("Feature importance error: {}", e.what());
            std::lock_guard<std::mutex> lock(result_mutex_);
            result_ = FeatureImportanceResult{};
            result_.error_message = e.what();
            has_result_ = true;
        }

        use.reset();
        is_computing_ = false;
    });
}

} // namespace cyxwiz
