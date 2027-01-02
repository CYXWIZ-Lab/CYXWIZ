#include "training_plot_panel.h"

#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <algorithm>
#include <cmath>

namespace cyxwiz {

void TrainingPlotPanel::SetPreferenceRun(preference::Run run) {
    std::lock_guard<std::mutex> lock(data_mutex_);
    preference_run_ = std::move(run);
    preference_split_ = 0;
    preference_layer_ = -1;
}

// RenderWindow holds data_mutex_. Read only the active run's measured series.
// The dashboard header owns pause, checkpoint, resume and export.
void TrainingPlotPanel::RenderPreferenceWorkspace() {
    const auto& run = preference_run_;
    const float width = ImGui::GetContentRegionAvail().x;
    const float em = ImGui::GetFontSize();
    const auto latest = [](const MetricSeries& s) -> std::optional<double> {
        if (s.values.empty() || !std::isfinite(s.values.back())) return {};
        return s.values.back();
    };
    const auto metric = [&](const char* name) -> std::optional<double> {
        for (const auto& s : custom_metrics_) if (s.name == name) return latest(s);
        return {};
    };
    // Keep pair loss on the same completed epochs as margin and gains, even mid-batch.
    preference::Split splits[] = {
        {run_train_rows_, latest(train_loss_epochs_), metric("Train Margin"), metric("Train Reward Accuracy"),
         metric("Train Token Accuracy")},
        {run_validation_rows_, latest(val_loss_), metric("Val Margin"), metric("Val Reward Accuracy"),
         metric("Val Token Accuracy")},
        {run_test_rows_, {}, {}, {}, {}}};
    if (has_test_metrics_ && test_preference_) {
        splits[2] = {run_test_rows_, test_loss_, test_margin_, 100.0 * test_reward_accuracy_, 100.0 * test_accuracy_};
    }
    ui::BeginCard("##preference");
    ui::CardTitle("Preference training", "DPO");
    ImGui::PushTextWrapPos(0);
    if (ImGui::CollapsingHeader("Model graph", ImGuiTreeNodeFlags_DefaultOpen)) {
        const int cols = std::clamp(static_cast<int>(width / (em * 11)), 1, 6);
        if (ImGui::BeginTable("##path", cols, ImGuiTableFlags_SizingStretchSame)) {
            const int count = static_cast<int>(run.layers.size());
            for (int i = 0; i < count + 2; ++i) {
                ImGui::TableNextColumn();
                ImGui::PushID(i);
                const char* name = i == 0 ? "Data loader" : i > count ? "DPO loss" : run.layers[i - 1].c_str();
                const ImVec2 start = ImGui::GetCursorPos();
                const float cell = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
                const float height = ImGui::CalcTextSize(name, nullptr, false, cell).y;
                if (ImGui::Selectable("##layer", preference_layer_ == i, 0, ImVec2(cell, height)))
                    preference_layer_ = i;
                ImGui::SetCursorPos(start);
                ImGui::TextWrapped("%s", name);
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        if (preference_layer_ == 0)
            ImGui::TextWrapped("%s  |  %d pairs per batch", run_dataset_.c_str(), run.batch_size);
        else if (preference_layer_ > 0 && preference_layer_ <= static_cast<int>(run.layers.size()))
            ImGui::TextWrapped("Layer %d   %s", preference_layer_, run.layers[preference_layer_ - 1].c_str());
        else
            ImGui::TextWrapped("Response targets   /   Beta %s   /   Learning rate %.6g", run.beta.c_str(),
                               run.learning_rate);
    }
    constexpr const char* names[] = {"Train", "Validation", "Held-out test"};
    if (width < em * 24) {
        ImGui::SetNextItemWidth(-1);
        ImGui::Combo("##split", &preference_split_, names, 3);
    } else if (ImGui::BeginTable("##splits", 3, ImGuiTableFlags_SizingStretchSame)) {
        for (int i = 0; i < 3; ++i) {
            ImGui::TableNextColumn();
            if (ImGui::Selectable(names[i], preference_split_ == i)) preference_split_ = i;
        }
        ImGui::EndTable();
    }
    const auto& split = splits[preference_split_];
    const auto summary = preference::Describe(split);
    if (ImGui::BeginTable("##stats", width >= em * 34 ? 3 : 1, ImGuiTableFlags_SizingStretchSame)) {
        const auto tile = [](const char* label, const std::string& value, const char* help) {
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", label);
            ui::Tooltip(help);
            ImGui::TextUnformatted(value.c_str());
        };
        tile("Pair loss", summary.loss, "Average preference loss per pair. Lower is better.");
        tile("Mean margin", summary.margin, preference::kMarginHelp);
        tile("Positive gains", summary.gains, preference::kGainHelp);
        ImGui::EndTable();
    }
    ImGui::TextWrapped("%zu pairs in split   /   Chosen token accuracy   %s", split.pairs, summary.tokens.c_str());
    if (ImGui::CollapsingHeader("Run inspector", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextWrapped("Frozen reference   %s", run.reference.empty() ? "Initial policy" : run.reference.c_str());
        if (!checkpoint_used_.empty()) ImGui::TextWrapped("Checkpoint   %s", checkpoint_used_.c_str());
        if (ImGui::TreeNode("Device and data")) {
            ImGui::TextWrapped("%s", run.device.c_str());
            ImGui::TextWrapped("%s   /   %d pairs per batch", run_dataset_.c_str(), run.batch_size);
            ImGui::TreePop();
        }
    }
    if (ImGui::TreeNode("Reading the metrics")) {
        ImGui::TextWrapped("Positive gains (reward accuracy)   %s", preference::kGainHelp);
        ImGui::TextWrapped("Mean margin   %s", preference::kMarginHelp);
        ImGui::TreePop();
    }
    ImGui::PopTextWrapPos();
    ui::EndCard();
}
}  // namespace cyxwiz
