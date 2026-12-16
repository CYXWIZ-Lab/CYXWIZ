#include "feature_importance_panel.h"
#include "../../core/label_vocabulary.h"
#include "../../data/data_table.h"
#include "../../core/data_analyzer.h"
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

void FeatureImportancePanel::Render() {
    if (!visible_) return;

    ImGui::SetNextWindowSize(ImVec2(900, 700), ImGuiCond_FirstUseEver);

    if (ImGui::Begin(ICON_FA_STAR " Feature Importance###FeatureImportance", &visible_)) {
        const auto active = TrainingManager::Instance().GetActiveModelSnapshot();
        const auto& model = active.model;
        run_.Refresh(model);
        RenderToolbar();

        ui::BeginSettingsColumn("feature_importance", 300.0f);
        RenderModel(model != nullptr, *active.info, model ? model->LayerCount() : 0);
        SuggestTarget(active.info->effective_label_column);
        RenderDataSelector();
        RenderConfiguration(model != nullptr, !model || model->AsSequentialModel() != nullptr);
        ui::BeginResultsArea();
        if (run_.Busy()) {
            RenderLoadingIndicator();
        } else if (run_.Result()) {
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
    if (ui::SecondaryButton(ICON_FA_FILE_EXPORT " Export", run_.CanExport(), "Compute importance first")) {
        ImGui::OpenPopup("ExportImportance");
    }
    if (run_.CanExport()) RenderExportOptions();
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

    if (ui::SecondaryButton("Load checkpoint...", load_checkpoint_ != nullptr && !run_.Busy(),
                            "Wait for the computation to finish", ui::ButtonSize::Regular, -FLT_MIN)) {
        load_checkpoint_();
    }
}

void FeatureImportancePanel::RenderDataSelector() {
    ui::SettingsSection("Data");
    source_.Render("importance_dataset", [this](std::shared_ptr<DataTable> table) { SetDataset(std::move(table)); });
    if (!current_table_) return;

    // Feature selection
    ui::FieldLabel("Features");
    std::string preview = std::to_string(selected_features_.size()) + " selected";
    if (ImGui::BeginCombo("##features", preview.c_str())) {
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
                run_.Invalidate();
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
                run_.Invalidate();
            }
        }
        ImGui::EndCombo();
    }
}

void FeatureImportancePanel::RenderConfiguration(bool has_model, bool layer_stack) {
    ui::SettingsSection("Method");
    const char* methods[] = {"Permutation Importance", "Drop-Column Importance", "Weight-Based"};
    ui::FieldLabel("Method");
    if (ImGui::Combo("##method", &method_, methods, IM_ARRAYSIZE(methods))) {
        run_.Invalidate();
    }

    // Method-specific options
    if (method_ == 0) {
        ui::FieldLabel("Repeats (more = less variance)");
        if (ImGui::SliderInt("##repeats", &n_repeats_, 1, 50)) {
            run_.Invalidate();
        }
    }

    // Scoring method (for permutation and drop-column)
    if (method_ < 2) {
        const char* scoring_methods[] = {"Accuracy", "MSE"};
        ui::FieldLabel("Scoring");
        if (ImGui::Combo("##scoring", &scoring_method_, scoring_methods, IM_ARRAYSIZE(scoring_methods))) {
            run_.Invalidate();
        }
    }

    ImGui::Spacing();
    const char* reason = !has_model                 ? "Needs an active model"
                       : method_ == 2 && !layer_stack
                           ? "Weight-Based reads the first layer; a graph with branches feeds its inputs to several. "
                             "Use Permutation or Drop-Column."
                       : !current_table_            ? "Pick a dataset first"
                       : method_ != 2 && target_column_ < 0 ? "Pick the target column"
                       : selected_features_.empty() ? "Select at least one feature"
                                                    : nullptr;
    if (ui::PrimaryButton("Compute importance", reason == nullptr && !run_.Busy(), reason,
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
    const auto& result = *run_.Result();

    if (!result.success) {
        ImGui::TextColored(ui::CurrentTokens().error, "Error: %s", result.error_message.c_str());
        return;
    }

    ImGui::Text("Method: %s", result.method.c_str());
    ImGui::Text("Baseline Score: %.4f", result.baseline_score);
    ImGui::Spacing();

    // Prepare sorted data for horizontal bar chart
    const auto& sorted_indices = result.ranking;
    std::vector<double> sorted_importances;
    std::vector<const char*> sorted_names;
    sorted_importances.reserve(sorted_indices.size());
    sorted_names.reserve(sorted_indices.size());

    for (int idx : sorted_indices) {
        sorted_importances.push_back(result.importances[idx]);
        sorted_names.push_back(result.feature_names[idx].c_str());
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

        ImPlot::EndPlot();
    }
}

void FeatureImportancePanel::RenderRankingTable() {
    const auto& result = *run_.Result();

    const ui::Tokens& t = ui::CurrentTokens();

    if (!result.success) {
        ImGui::TextColored(t.error, "Error: %s", result.error_message.c_str());
        return;
    }

    int n_cols = result.importances_std.empty() ? 3 : 4;

    if (ImGui::BeginTable("RankingTable", n_cols,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                          ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY,
                          ImVec2(0, 400))) {

        ImGui::TableSetupColumn("Rank", ImGuiTableColumnFlags_WidthFixed, 50);
        ImGui::TableSetupColumn("Feature", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Importance", ImGuiTableColumnFlags_WidthFixed, 100);
        if (!result.importances_std.empty()) {
            ImGui::TableSetupColumn("Std Dev", ImGuiTableColumnFlags_WidthFixed, 80);
        }
        ImGui::TableHeadersRow();

        for (size_t rank = 0; rank < result.ranking.size(); rank++) {
            int idx = result.ranking[rank];

            ImGui::TableNextRow();

            // Color based on importance
            float importance = static_cast<float>(result.importances[idx]);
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
            ImGui::Text("%s", result.feature_names[idx].c_str());

            ImGui::TableNextColumn();
            ImGui::TextColored(color, "%.4f", result.importances[idx]);

            if (!result.importances_std.empty()) {
                ImGui::TableNextColumn();
                ImGui::Text("+/- %.4f", result.importances_std[idx]);
            }
        }

        ImGui::EndTable();
    }

    // Summary
    ImGui::Spacing();
    ImGui::Text("Top 3 Features:");
    for (size_t i = 0; i < std::min(size_t(3), result.ranking.size()); i++) {
        int idx = result.ranking[i];
        ImGui::BulletText("%s (%.2f%%)", result.feature_names[idx].c_str(),
                         result.importances[idx] * 100);
    }
}

void FeatureImportancePanel::RenderExportOptions() {
    if (ImGui::BeginPopup("ExportImportance")) {
        ImGui::Text("Export Feature Importance");
        ImGui::Separator();

        ImGui::InputText("File Path", export_path_, sizeof(export_path_));

        if (ImGui::Button("Save CSV")) {
            const auto& result = *run_.Result();

            std::ofstream file(export_path_);
            if (file) {
                file << "Rank,Feature,Importance";
                if (!result.importances_std.empty()) {
                    file << ",Std_Dev";
                }
                file << "\n";

                for (size_t rank = 0; rank < result.ranking.size(); rank++) {
                    int idx = result.ranking[rank];
                    file << (rank + 1) << "," << result.feature_names[idx] << ","
                         << result.importances[idx];
                    if (!result.importances_std.empty()) {
                        file << "," << result.importances_std[idx];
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
    // A numeric label is also a feature column; it is the target, not an input.
    const auto feature = std::find(feature_columns_.begin(), feature_columns_.end(), label_column);
    if (feature != feature_columns_.end()) {
        const int index = static_cast<int>(feature - feature_columns_.begin());
        selected_features_.erase(std::remove(selected_features_.begin(), selected_features_.end(), index),
                                 selected_features_.end());
    }
}

void FeatureImportancePanel::SetDataset(std::shared_ptr<DataTable> table) {
    current_table_ = table;
    selected_features_.clear();
    target_column_ = -1;
    target_suggested_ = false;
    run_.Invalidate();

    feature_columns_.clear();
    numeric_columns_.clear();
    if (current_table_) {
        const auto& headers = current_table_->GetHeaders();
        for (size_t i = 0; i < current_table_->GetColumnCount(); i++) {
            auto dtype = DataAnalyzer::DetectColumnType(*current_table_, i);
            if (dtype == ColumnDataType::Numeric || dtype == ColumnDataType::Integer) {
                numeric_columns_.push_back(i);
                feature_columns_.push_back(i < headers.size() ? headers[i] : "Column " + std::to_string(i));
                selected_features_.push_back(static_cast<int>(feature_columns_.size()) - 1);
            }
        }
    }
}

FeatureImportancePanel::Inputs FeatureImportancePanel::PrepareData(const ActiveModelInfo& info) const {
    Inputs input;
    // The picker already classified each column. Keep the original table order
    // when a user deselects and then reselects a feature.
    auto selected = selected_features_;
    std::sort(selected.begin(), selected.end());
    std::vector<size_t> feature_indices;
    for (const int index : selected) {
        feature_indices.push_back(numeric_columns_[index]);
        input.names.push_back(feature_columns_[index]);
    }

    // Weight importance reads only the names and the model parameters.
    if (method_ == 2 || feature_indices.empty()) return input;
    const size_t n_rows = current_table_->GetRowCount();
    // Extract y data: the classes the model's outputs stand for (TOFIX242
    // 2.7f, Q-b2). The analysed column is the active model's label: every cell
    // through the trained run's label policy (texts and renumbered numbers
    // alike). Otherwise texts in the policy's order and numbers as they are.
    const auto& headers = current_table_->GetHeaders();
    const size_t target = static_cast<size_t>(target_column_);
    const bool trained_label = info.label_policy && target < headers.size() &&
                               headers[target] == info.effective_label_column;
    {
        // Drop the string column before allocating the numeric feature matrix.
        std::vector<std::string> cells(n_rows);
        bool text_target = false;
        for (size_t row = 0; row < n_rows; ++row) {
            cells[row] = current_table_->GetCellAsString(row, target);
            if (!text_target && !cells[row].empty())
                text_target = !DataAnalyzer::ToDouble(current_table_->GetCell(row, target)).has_value();
        }
        input.targets = AnalysisClassTargets(cells, text_target, trained_label ? info.label_policy.get() : nullptr);
    }
    // Only materialize rows that have a scoreable target.
    input.rows.reserve(n_rows);
    for (size_t row = 0; row < n_rows; ++row) {
        if (std::isnan(input.targets[row])) continue;
        input.targets[input.rows.size()] = input.targets[row];
        auto& values = input.rows.emplace_back(feature_indices.size());
        for (size_t j = 0; j < feature_indices.size(); ++j)
            values[j] = DataAnalyzer::ToDouble(current_table_->GetCell(row, feature_indices[j])).value_or(0.0);
    }
    if (input.rows.size() < n_rows)
        spdlog::info("Feature importance: {} of {} rows have no class and are left out", n_rows - input.rows.size(), n_rows);
    input.targets.resize(input.rows.size());
    return input;
}

void FeatureImportancePanel::RunImportanceAnalysis() {
    auto& training = TrainingManager::Instance();
    if (run_.Busy() || !current_table_ || (method_ != 2 && target_column_ < 0)) return;
    std::string busy;
    auto use = ActiveModelUse::TryClaim("Feature Importance", training.IsTrainingActive(),
                                        TestManager::Instance().IsTestingActive(), &busy);
    const auto active = training.GetActiveModelSnapshot();
    if (!active.model) return;
    if (!use) {
        run_.Fail(active.model, busy + "; compute importance when it has finished.");
        return;
    }

    try {
        auto input = PrepareData(*active.info);
        if (input.names.empty() || (method_ != 2 && input.rows.empty())) {
            run_.Fail(active.model, "No usable rows or features. Check the target and selected columns.");
            return;
        }
        progress_feature_ = 0;
        total_features_ = static_cast<int>(input.names.size());
        auto compute = [this, model = active.model, model_device = active.info->model_device,
                        input = std::move(input), method = method_, repeats = n_repeats_,
                        scoring = std::string(scoring_method_ == 0 ? "accuracy" : "mse"), use = std::move(use)] {
            (void)use;  // keep the active model claim through the last forward
            FeatureImportanceResult result;
            if (model_device) {
                const auto activation = Device(model_device->type, model_device->device_id).ActivateExact(false);
                if (!activation.success) {
                    result.error_message = "Could not switch to the device that holds the model: " + activation.message;
                    return result;
                }
            }
            model->SetTraining(false);
            const FeatureImportanceAnalyzer::ModelForward forward = [&model](const Tensor& batch) {
                return model->Forward(batch);
            };
            switch (method) {
                case 0: {
                    // Permutation importance
                    spdlog::info("Computing permutation importance with {} repeats", repeats);

                    auto callback = [this](int current, int total) {
                        progress_feature_ = current;
                        total_features_ = total;
                    };

                    result = FeatureImportanceAnalyzer::ComputePermutationImportance(
                        forward, input.rows, input.targets, input.names, repeats, scoring, callback);
                    break;
                }

                case 1: {
                    // Drop-column importance
                    spdlog::info("Computing drop-column importance");
                    result = FeatureImportanceAnalyzer::ComputeDropColumnImportance(
                        forward, input.rows, input.targets, input.names, scoring);
                    break;
                }

                case 2: {
                    // Weight-based importance
                    spdlog::info("Computing weight-based importance");
                    if (SequentialModel* stack = model->AsSequentialModel()) {
                        result = FeatureImportanceAnalyzer::ComputeWeightImportance(*stack, input.names);
                    } else {
                        result.success = false;
                        result.error_message = "Weight-Based reads the first layer; a graph with branches feeds its "
                                               "inputs to several. Use Permutation or Drop-Column.";
                    }
                    break;
                }
            }
            return result;
        };
        // Release the model claim and the input rows on completion, even if the panel is hidden.
        run_.Start(active.model, std::async(std::launch::async, [task = std::move(compute)]() mutable {
            auto work = std::move(task);
            return work();
        }));
    } catch (const std::exception& e) {
        run_.Fail(active.model, e.what());
    }
}

} // namespace cyxwiz
