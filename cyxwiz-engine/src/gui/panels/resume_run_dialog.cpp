#include "resume_run_dialog.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/training_manager.h"
#include "../../core/user_folders.h"

#include <imgui.h>
#include <algorithm>
#include <spdlog/spdlog.h>

namespace cyxwiz {

namespace {
constexpr const char* kTitle = "Resume a run";
}

std::filesystem::path GraphRunsFolder(const std::vector<gui::MLNode>& nodes, const std::string& project_root,
                                      const std::string& project_checkpoints) {
    namespace fs = std::filesystem;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataLoader) continue;
        const auto it = node.parameters.find("checkpoint_dir");
        if (it == node.parameters.end() || it->second.empty()) break;
        const fs::path folder(it->second);
        if (!folder.is_relative()) return folder.lexically_normal();
        if (!project_root.empty()) return (fs::path(project_root) / folder).lexically_normal();
        return (NoProjectRunDir("checkpoints") / folder).lexically_normal();
    }
    if (!project_checkpoints.empty()) return project_checkpoints;
    return NoProjectRunDir("checkpoints");
}

void ResumeRunDialog::Open(const std::filesystem::path& folder, const ResumeRunRequest& now) {
    folder_ = folder;
    now_ = now;
    list_ = BuildResumeRunList(folder, now);
    selected_.clear();
    for (const auto& row : list_.rows) {
        if (row.can_resume) {
            selected_ = row.path.string();
            break;
        }
    }
    if (selected_.empty() && !list_.rows.empty()) selected_ = list_.rows.front().path.string();
    open_request_ = true;
    spdlog::info("Resume a run: {} run(s) with a resume checkpoint in {}", list_.rows.size(), folder.string());
}

void ResumeRunDialog::Render() {
    if (open_request_) {
        ImGui::OpenPopup(kTitle);
        open_request_ = false;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::SetNextWindowSize(ImVec2(820.0f, 440.0f), ImGuiCond_Appearing);
    bool open = true;
    if (!ImGui::BeginPopupModal(kTitle, &open, ImGuiWindowFlags_NoSavedSettings)) return;

    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", list_.heading.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();

    const ResumeRunRow* chosen = nullptr;
    const float footer = ImGui::GetFrameHeightWithSpacing() * 2.0f + ImGui::GetTextLineHeightWithSpacing() * 3.0f +
                         (details_open_ ? ImGui::GetTextLineHeightWithSpacing() * 6.0f : 0.0f);
    if (list_.rows.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(list_.empty_text.c_str());
        ImGui::PopTextWrapPos();
    } else if (ImGui::BeginTable("##resume_runs", 4,
                                 ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY |
                                     ImGuiTableFlags_PadOuterX,
                                 ImVec2(0.0f, std::max(120.0f, ImGui::GetContentRegionAvail().y - footer)))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Run", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Continues at", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Saved (UTC)", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("Exact", ImGuiTableColumnFlags_WidthStretch, 0.9f);
        ImGui::TableHeadersRow();
        for (const auto& row : list_.rows) {
            ImGui::PushID(row.path.string().c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const bool selected = selected_ == row.path.string();
            const ImVec4 text = row.can_resume ? t.text : t.text_dim;
            ImGui::PushStyleColor(ImGuiCol_Text, text);
            if (ImGui::Selectable(row.run.c_str(), selected, ImGuiSelectableFlags_SpanAllColumns))
                selected_ = row.path.string();
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && row.can_resume &&
                on_resume_) {
                on_resume_(row.path);
                ImGui::CloseCurrentPopup();
            }
            ImGui::TableNextColumn();
            ImGui::TextColored(text, "%s", row.continues_at.c_str());
            ImGui::TableNextColumn();
            ImGui::TextColored(text, "%s", row.saved.c_str());
            ImGui::TableNextColumn();
            const ImVec4 tone = !row.can_resume ? t.error : row.exact ? t.success : t.warning;
            ImGui::TextColored(tone, ICON_FA_CIRCLE " ");
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::TextColored(text, "%s", row.status.c_str());
            ui::Tooltip(row.status_tooltip.c_str());
            if (selected) chosen = &row;
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    if (chosen) {
        ImGui::Spacing();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(chosen->can_resume ? t.text : t.error, "%s", chosen->line.c_str());
        ImGui::PopTextWrapPos();
        if (ui::LinkButton(details_open_ ? "Hide details##resume" : "Details##resume")) details_open_ = !details_open_;
        if (details_open_ && ImGui::BeginTable("##resume_details", 4, ImGuiTableFlags_SizingStretchProp)) {
            for (size_t i = 0; i < chosen->details.size(); ++i) {
                if (i % 2 == 0) ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(t.text_dim, "%s", chosen->details[i].first.c_str());
                ImGui::TableNextColumn();
                ImGui::TextWrapped("%s", chosen->details[i].second.c_str());
            }
            ImGui::EndTable();
        }
    }

    // Cancel, Resume: the one main action on the right.
    const bool training = TrainingManager::Instance().IsTrainingActive();
    const std::string why = training ? "Training is running. Stop it first."
                            : !chosen ? "Pick a run first."
                            : !chosen->can_resume ? chosen->status_tooltip
                                                  : std::string();
    ImGui::Spacing();
    const float buttons = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) +
                          ui::ButtonWidth(ICON_FA_ROTATE_RIGHT " Resume", ui::ButtonSize::Regular) +
                          ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - buttons));
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) ImGui::CloseCurrentPopup();
    ImGui::SameLine();
    if (ui::PrimaryButton(ICON_FA_ROTATE_RIGHT " Resume", why.empty(), why.c_str()) && chosen && on_resume_) {
        on_resume_(chosen->path);
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

}  // namespace cyxwiz
