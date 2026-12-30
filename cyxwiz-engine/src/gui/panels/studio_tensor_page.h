#pragma once
#include "studio_debugger_colors.h"
#include "../../core/studio_live_debug.h"
#include "studio_debugger_widgets.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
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

inline bool RuleEditor(WatchRule& rule, bool backward, bool returning = false) {
    ImGui::SetNextItemWidth(std::min(178.f, ImGui::GetContentRegionAvail().x));
    bool changed = ImGui::Combo("##condition", &rule.condition,
                                returning ? "Gradient returns\0Maximum exceeds\0NaN or infinity\0" :
                                backward ? "Gradient arrives\0Maximum exceeds\0NaN or infinity\0"
                                         : "Call completes\0Maximum exceeds\0NaN or infinity\0");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("%s", rule.condition == 1 ? "Largest signed value, first location on a tie" :
                          rule.condition == 2 ? "First NaN or infinity in row-major order" :
                                                "Match an observed call regardless of its values");
    if (rule.condition == 1) {
        SameLineIfFits(130.f);
        changed |= ui::NumberField("##limit", &rule.threshold,
                                   {-1.e30, 1.e30, 0., "%.8g", 112.f, "Match strictly above this maximum limit"});
    }
    return changed;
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

inline void Grid(const float* values, int count, int begin, int& offset, const std::vector<size_t>& shape,
                 int match = -1, bool breach = false, bool numbers = false) {
    if (count <= 0 || offset < begin || offset >= begin + count) return;
    const float available = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const float width = numbers ? ImGui::CalcTextSize("-8.88e-38").x + 12.f : 16.f;
    const int cols = std::clamp(int(available / width), 1, numbers ? 8 : 16);
    const float cell = std::min(numbers ? 110.f : 24.f, available / cols);
    const float height = numbers ? ImGui::GetTextLineHeight() + 10.f : cell;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton("##pageGrid", {cell*cols,height*((count+cols-1)/cols)});
    const auto mouse = ImGui::GetMousePos();
    const int hover = int((mouse.y-p.y)/height)*cols + int((mouse.x-p.x)/cell);
    if (ImGui::IsItemHovered() && hover >= 0 && hover < count) {
        ImGui::SetTooltip("Offset %d  %s  %.9g", begin+hover, Coordinates(shape,begin+hover).c_str(), values[hover]);
        if (clicked) offset = begin+hover;
    }
    float peak = 0.f;
    for (int i=0; i<count; ++i) if (std::isfinite(values[i])) peak = std::max(peak,std::abs(values[i]));
    for (int i=0; i<count; ++i) {
        const ImVec2 pos(p.x + i%cols*cell, p.y + i/cols*height);
        const ImVec2 end(pos.x+cell-1,pos.y+height-1);
        const float v = values[i];
        const bool matched = begin+i == match;
        const bool invalid = !std::isfinite(v);
        const auto color = invalid || (matched && breach) ? DebuggerDanger() :
                           matched ? DebuggerInfo() : v < 0 ? (numbers ? DebuggerInfo() : DebuggerWarning()) : DebuggerSuccess();
        const float intensity = peak && !invalid ? std::abs(v)/peak : 0.f;
        const float alpha = invalid || matched ? (numbers ? .52f : 1.f) :
                            numbers ? .10f + .25f * intensity : .14f + .86f * intensity;
        ImGui::GetWindowDrawList()->AddRectFilled(pos,end,DebuggerU32(color,alpha),2.f);
        if (numbers) {
            char text[32];
            const float mag = std::abs(v);
            if (invalid) std::snprintf(text, sizeof(text), "%s", std::isnan(v) ? "NaN" : v < 0 ? "-Inf" : "+Inf");
            else std::snprintf(text, sizeof(text), (mag > 0 && mag < .001f) || mag >= 1000.f ? "%.2e" : "%.3f", v);
            const auto size = ImGui::CalcTextSize(text);
            ImGui::GetWindowDrawList()->AddText({pos.x+(cell-size.x)*.5f,pos.y+(height-size.y)*.5f},
                                                 DebuggerU32(DebuggerBright()), text);
        }
        if (i+begin == offset) ImGui::GetWindowDrawList()->AddRect(pos,end,DebuggerU32(DebuggerBright()),2.f);
    }
    ImGui::TextWrapped("%s   %.9g", Coordinates(shape,offset).c_str(), values[offset-begin]);
}
} // namespace cyxwiz::studio_page
