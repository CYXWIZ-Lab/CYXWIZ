#include "resume_run_dialog.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/path_text.h"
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
    Open(BuildResumeRunList(folder, now));
}

void ResumeRunDialog::Open(ResumeRunList list) {
    list_ = std::move(list);
    selected_ = 0;
    for (size_t i = 0; i < list_.rows.size(); ++i) {
        if (list_.rows[i].can_resume) {
            selected_ = i;
            break;
        }
    }
    open_request_ = true;
    spdlog::info("Resume a run: {} listed in {}", list_.rows.size(), PathText(list_.folder));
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

    // Why nothing may start now (a training or a PPO run), the same for the
    // button and a double-click.
    const std::string busy = busy_reason_ ? busy_reason_() : std::string();
    bool resume_requested = false;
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
        for (size_t i = 0; i < list_.rows.size(); ++i) {
            const auto& row = list_.rows[i];
            ImGui::PushID(&row);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const bool selected = selected_ == i;
            const ImVec4 text = row.can_resume ? t.text : t.text_dim;
            ImGui::PushStyleColor(ImGuiCol_Text, text);
            if (ImGui::Selectable(row.run.c_str(), selected, ImGuiSelectableFlags_SpanAllColumns)) selected_ = i;
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                ResumeRunBlockedReason(list_, &row, busy).empty() && on_resume_) {
                selected_ = i;
                resume_requested = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::TableNextColumn();
            ImGui::TextColored(text, "%s", row.continues_at.c_str());
            ImGui::TableNextColumn();
            ImGui::TextColored(text, "%s", row.saved.c_str());
            ImGui::TableNextColumn();
            // A caution: it cannot go on now, and a setting of the graph (or a run to stop) is all that is in the way
            const ImVec4 tone = row.caution ? t.warning : !row.can_resume ? t.error : row.exact ? t.success : t.warning;
            ImGui::TextColored(tone, ICON_FA_CIRCLE " ");
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::TextColored(text, "%s", row.status.c_str());
            ui::Tooltip(row.status_tooltip.c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    // Resolve after the click. The old row may already have been drawn.
    const ResumeRunRow* chosen = selected_ < list_.rows.size() ? &list_.rows[selected_] : nullptr;
    std::filesystem::path open_graph;  // the run's graph, asked for: opened once this window has closed
    if (chosen) {
        ImGui::Spacing();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(chosen->can_resume || chosen->caution ? t.text : t.error, "%s", chosen->line.c_str());
        ImGui::PopTextWrapPos();
        if (ui::LinkButton(details_open_ ? "Hide details##resume" : "Details##resume")) details_open_ = !details_open_;
        // The run's own graph, where the graph on the canvas is what stands in the way
        if (!chosen->can_resume && !chosen->caution && !chosen->graph_file.empty() && on_open_graph_) {
            ImGui::SameLine(0.0f, t.space_lg);
            if (ui::LinkButton((std::string(kOpenRunGraph) + "##resume").c_str())) {
                open_graph = chosen->graph_file;
                ImGui::CloseCurrentPopup();
            }
            ui::Tooltip(kOpenRunGraphHelp);
        }
        if (details_open_ && !chosen->details.empty()) {
            // As tall as its lines, up to the six the list leaves room for (`footer`), with a scroll bar of
            // its own beyond: a run with long details never pushes Cancel and Resume out of the window
            ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f),
                                                ImVec2(FLT_MAX, ImGui::GetTextLineHeightWithSpacing() * 6.0f));
            if (ImGui::BeginChild("##resume_details_area", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AutoResizeY)) {
                if (ImGui::BeginTable("##resume_details", 4, ImGuiTableFlags_SizingStretchProp)) {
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
            ImGui::EndChild();
        }
    }

    // Cancel, Resume: the one main action on the right.
    const std::string why = ResumeRunBlockedReason(list_, chosen, busy);
    ImGui::Spacing();
    const float buttons = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) +
                          ui::ButtonWidth(ICON_FA_ROTATE_RIGHT " Resume", ui::ButtonSize::Regular) +
                          ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - buttons));
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) ImGui::CloseCurrentPopup();
    ImGui::SameLine();
    if (ui::PrimaryButton(ICON_FA_ROTATE_RIGHT " Resume", why.empty(), why.c_str()) && chosen && on_resume_) {
        resume_requested = true;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    // A callback can reopen the dialog and replace all the rows.
    if (resume_requested && chosen && why.empty() && on_resume_) {
        const auto path = chosen->path;
        on_resume_(path);
    } else if (!open_graph.empty()) {
        on_open_graph_(open_graph);
    }
}

}  // namespace cyxwiz
