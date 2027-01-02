#pragma once
#include "../ui_tokens.h"
#include <imgui.h>
#include <string>
namespace cyxwiz::rollout_ui {
inline void Text(const std::string& s) {
    ImGui::TextWrapped("%s", s.c_str());
}
inline void Hint(const std::string& s) {
    ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
    Text(s);
    ImGui::PopStyleColor();
}
inline void SourceLabel(const std::string& path) {
    const auto name = path.substr(path.find_last_of("/\\") + 1);
    Text(name.empty() ? path : name);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", path.c_str());
}
inline void Next(float width = 105) {
    if (ImGui::GetItemRectMax().x + width < ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x)
        ImGui::SameLine();
}
template <class F> void Card(const char* id, F draw) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::CurrentTokens().bg_panel);
    if (ImGui::BeginChild(id, ImVec2(0, 0),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding)) {
        try {
            draw();
        } catch (...) {
            ImGui::EndChild();
            ImGui::PopStyleColor();
            throw;
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}
template <class A, class B> void Columns(const char* id, A left, B right) {
    if (ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * 55) {
        left();
        right();
        return;
    }
    if (ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Sources", ImGuiTableColumnFlags_WidthStretch, .32f);
        ImGui::TableSetupColumn("Details", ImGuiTableColumnFlags_WidthStretch, .68f);
        try {
            ImGui::TableNextColumn();
            left();
            ImGui::TableNextColumn();
            right();
        } catch (...) {
            ImGui::EndTable();
            throw;
        }
        ImGui::EndTable();
    }
}
} // namespace cyxwiz::rollout_ui
