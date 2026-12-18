#pragma once
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <string>

namespace cyxwiz::studio_page {
inline std::string Coordinates(const std::vector<size_t>& shape, size_t offset) {
    std::string text;
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        if (!*it) return "Empty";
        text = std::to_string(offset % *it) + (text.empty() ? "" : ", ") + text;
        offset /= *it;
    }
    return "[" + text + "]";
}

inline void Navigate(int& offset, int count) {
    if (count <= 0) return;
    offset = std::clamp(offset, 0, count - 1);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Offset");
    ImGui::SameLine();
    ui::NumberField("##offset", &offset, 0, count - 1, 0, 96.f, "Zero-based flat position in this tensor");
    SameLineIfFits(220.f);
    int page = offset / 64 + 1;
    const int pages = (count - 1) / 64 + 1;
    if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##previous", page > 1, "First page")) --page;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Previous 64 values");
    ImGui::SameLine();
    ui::NumberField("##page", &page, 1, pages, 0, 70.f, "Jump to page (64 values per page)");
    ImGui::SameLine();
    ImGui::Text("/ %d", pages);
    SameLineIfFits(36.f);
    if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##next", page < pages, "Last page")) ++page;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Next 64 values");
    offset = std::min(count - 1, (page - 1) * 64 + offset % 64);
}

inline void Grid(const float* values, int count, int begin, int& offset, const std::vector<size_t>& shape) {
    if (count <= 0 || offset < begin || offset >= begin + count) return;
    const int cols = std::clamp(int(ImGui::GetContentRegionAvail().x / 16.f), 4, 16);
    const float cell = std::min(24.f, ImGui::GetContentRegionAvail().x / cols);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton("##pageGrid", {cell*cols,cell*((count+cols-1)/cols)});
    const auto mouse = ImGui::GetMousePos();
    const int hover = int((mouse.y-p.y)/cell)*cols + int((mouse.x-p.x)/cell);
    if (ImGui::IsItemHovered() && hover >= 0 && hover < count) {
        ImGui::SetTooltip("Offset %d  %s  %.9g", begin+hover, Coordinates(shape,begin+hover).c_str(), values[hover]);
        if (clicked) offset = begin+hover;
    }
    float peak = 0.f;
    for (int i=0; i<count; ++i) if (std::isfinite(values[i])) peak = std::max(peak,std::abs(values[i]));
    for (int i=0; i<count; ++i) {
        const ImVec2 pos(p.x + i%cols*cell, p.y + i/cols*cell);
        const ImVec2 end(pos.x+cell-1,pos.y+cell-1);
        const float v = values[i];
        const auto color = !std::isfinite(v) ? DebuggerBright() : v < 0 ? DebuggerWarning() : DebuggerSuccess();
        ImGui::GetWindowDrawList()->AddRectFilled(pos,end,DebuggerU32(color,
            peak && std::isfinite(v) ? .14f + .86f*(std::abs(v)/peak) : v == 0 ? .14f : 1.f),2.f);
        if (i+begin == offset) ImGui::GetWindowDrawList()->AddRect(pos,end,DebuggerU32(DebuggerBright()),2.f);
    }
    ImGui::TextWrapped("%s   %.9g", Coordinates(shape,offset).c_str(), values[offset-begin]);
}
} // namespace cyxwiz::studio_page
