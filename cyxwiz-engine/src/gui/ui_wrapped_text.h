#pragma once

#include <imgui.h>
#include <string>

namespace cyxwiz::ui {

// ImGui also breaks at punctuation. Prefer spaces so a sign, decimal point
// and digits stay together. A single oversized word can still wrap normally.
inline void SpaceWrappedText(std::string text, const ImVec4& colour) {
    const float width = ImGui::GetContentRegionAvail().x;
    size_t line = 0;
    for (size_t start = 0; start < text.size();) {
        const size_t next = text.find_first_of(" \n", start);
        const size_t end = next == std::string::npos ? text.size() : next;
        if (start > line && ImGui::CalcTextSize(text.data() + line, text.data() + end).x > width) {
            text[start - 1] = '\n';
            line = start;
        }
        if (end == text.size()) break;
        if (text[end] == '\n') line = end + 1;
        start = end + 1;
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopStyleColor();
    ImGui::PopTextWrapPos();
}

}  // namespace cyxwiz::ui
