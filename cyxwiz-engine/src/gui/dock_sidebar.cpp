// The Engine's sidebar and the host of the Studio toolbar. Apart from dock_style.cpp,
// which the Server Node's window shares with the theme.
#include "appearance_settings.h"
#include "interface_icons.h"
#include "../core/menu_presentation.h"
#include "dock_style.h"
#include "separate_windows.h"
#include <algorithm>
#include <cctype>

namespace gui {

bool DockStyle::BeginStudioToolbarHost(float height, const ImVec4& background) {
    auto* node = ImGui::GetWindowDockNode();
    if (!node || !ImGui::DockNodeGetRootNode(node)->IsDockSpace() ||
        ImGui::GetWindowViewport() != ImGui::GetMainViewport()) return false;

    // This viewport inset is shared by the dockspace and the sidebar.
    NextWindowStaysInMain();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, background);
    ImGui::BeginViewportSideBar("##StudioControls", ImGui::GetMainViewport(), ImGuiDir_Up, height,
                                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoDocking |
                                ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                ImGuiWindowFlags_NoMove);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    return true;
}

void DockStyle::EndStudioToolbarHost() {
    // Return mouse focus to the graph without interrupting keyboard navigation,
    // popup commands, text editing, or a command that focused another panel.
    const bool return_focus = ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) &&
                              !ImGui::IsAnyItemActive() && !ImGui::GetIO().WantTextInput &&
                              !ImGui::GetIO().NavVisible && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
    ImGui::End();
    if (return_focus) ImGui::SetWindowFocus();
}

bool DockStyle::RenderSidebarToggles(float bottom_inset) {
    bool any_changed = false;

    if (panels_.empty() || sidebar_position_ == SidebarPosition::Hidden) {
        return false;
    }

    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiStyle& style = ImGui::GetStyle();

    // Sidebar geometry: one 26 px square per panel, a thin line between
    // groups, the action entries (Command Palette) pinned at the bottom.
    const float sidebar_width = kSidebarWidth;
    const float icon_size = std::clamp(ImGui::GetFontSize() + 10.0f, 26.0f, sidebar_width - 4.0f);
    const float icon_gap = 3.0f;
    const float group_gap = 9.0f;
    const float edge_pad = 5.0f;
    const float hover_zone = 50.0f;  // Edge zone that reveals the sidebar

    const bool left_side = (sidebar_position_ == SidebarPosition::Left);

    // Hover detection with hysteresis (auto-hide)
    ImVec2 hover_zone_min, hover_zone_max;
    if (left_side) {
        hover_zone_min = ImVec2(viewport->WorkPos.x, viewport->WorkPos.y);
        hover_zone_max = ImVec2(viewport->WorkPos.x + hover_zone + sidebar_width,
                                viewport->WorkPos.y + viewport->WorkSize.y);
    } else {
        hover_zone_min = ImVec2(viewport->WorkPos.x + viewport->WorkSize.x - sidebar_width - hover_zone,
                                viewport->WorkPos.y);
        hover_zone_max = ImVec2(viewport->WorkPos.x + viewport->WorkSize.x,
                                viewport->WorkPos.y + viewport->WorkSize.y);
    }
    const ImVec2 mouse_pos = io.MousePos;
    const bool in_hover_zone = (mouse_pos.x >= hover_zone_min.x && mouse_pos.x <= hover_zone_max.x &&
                                mouse_pos.y >= hover_zone_min.y && mouse_pos.y <= hover_zone_max.y);
    if (in_hover_zone) {
        sidebar_hovered_ = true;
        sidebar_hover_timer_ = 0.3f;
    } else if (sidebar_hover_timer_ > 0.0f) {
        sidebar_hover_timer_ -= io.DeltaTime;
        if (sidebar_hover_timer_ <= 0.0f) sidebar_hovered_ = false;
    }

    // Slide in and out
    const float target_visibility = (sidebar_auto_hide_ && !sidebar_hovered_) ? 0.0f : 1.0f;
    const float speed = 8.0f;
    if (sidebar_visibility_ < target_visibility) {
        sidebar_visibility_ = std::min(sidebar_visibility_ + speed * io.DeltaTime, target_visibility);
    } else if (sidebar_visibility_ > target_visibility) {
        sidebar_visibility_ = std::max(sidebar_visibility_ - speed * io.DeltaTime, target_visibility);
    }
    if (sidebar_visibility_ < 0.01f) return false;

    const float slide_offset = (1.0f - sidebar_visibility_) * sidebar_width;
    const ImVec2 sidebar_pos = left_side
        ? ImVec2(viewport->WorkPos.x - slide_offset, viewport->WorkPos.y)
        : ImVec2(viewport->WorkPos.x + viewport->WorkSize.x - sidebar_width + slide_offset,
                 viewport->WorkPos.y);
    // The work area already starts below the menu bar; the sidebar stops above
    // the status bar like the dockspace (a 32 px top offset left a strip of
    // dock background, and the last icons ran over the status bar).
    const float sidebar_height = viewport->WorkSize.y - bottom_inset;
    const float alpha = sidebar_visibility_;

    // Only the panel list scrolls. Keep the palette above the status bar.
    const auto actions = std::count_if(panels_.begin(), panels_.end(),
                                       [](const auto& panel) { return !panel.visible_ptr; });
    const float pinned_height = actions ? edge_pad + static_cast<float>(actions) * (icon_size + icon_gap) : 0.0f;

    // Colours come from the active theme.
    auto themed = [&style, alpha](ImGuiCol col) {
        ImVec4 c = style.Colors[col];
        c.w *= alpha;
        return ImGui::ColorConvertFloat4ToU32(c);
    };
    ImVec4 window_bg = style.Colors[ImGuiCol_MenuBarBg];
    window_bg.w = 0.97f * alpha;

    ::gui::NextWindowStaysInMain();
    ImGui::SetNextWindowPos(sidebar_pos);
    ImGui::SetNextWindowSize(ImVec2(sidebar_width, sidebar_height));
    ImGui::SetNextWindowBgAlpha(window_bg.w);

    const ImGuiWindowFlags sidebar_flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                           ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                                           ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                           ImGuiWindowFlags_NoFocusOnAppearing;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 4.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, window_bg);

    if (ImGui::Begin("##SidebarPanel", nullptr, sidebar_flags)) {
        ImDrawList* draw_list = ImGui::GetWindowDrawList();

        if (sidebar_visibility_ >= 0.5f) {
            const float x = sidebar_pos.x + (sidebar_width - icon_size) * 0.5f;

            auto draw_toggle = [&](PanelVisibility& panel, float y) {
                const bool is_action = panel.visible_ptr == nullptr;
                const bool is_visible = panel.visible_ptr ? *panel.visible_ptr : false;
                const ImVec2 icon_min(x, y);
                const ImVec2 icon_max(x + icon_size, y + icon_size);

                ImGui::SetCursorScreenPos(icon_min);
                ImGui::PushID(panel.name.c_str());
                const bool clicked = ImGui::InvisibleButton("##toggle", ImVec2(icon_size, icon_size),
                                                            ImGuiButtonFlags_EnableNav);
                const bool focused = io.NavVisible && ImGui::IsItemFocused();
                const bool hovered = ImGui::IsItemHovered() || focused;
                ImGui::PopID();

                if (is_visible || hovered) {
                    draw_list->AddRectFilled(icon_min, icon_max,
                                             themed(hovered ? ImGuiCol_HeaderHovered : ImGuiCol_Header), 5.0f);
                }
                if (is_visible) {
                    // Accent bar on the outer edge marks a shown panel.
                    const float bar_x = left_side ? sidebar_pos.x : sidebar_pos.x + sidebar_width - 3.0f;
                    draw_list->AddRectFilled(ImVec2(bar_x, icon_min.y + 5.0f), ImVec2(bar_x + 3.0f, icon_max.y - 5.0f),
                                             themed(ImGuiCol_CheckMark), 1.5f);
                }

                const std::string label = panel.icon.empty()
                    ? std::string(1, static_cast<char>(std::toupper(static_cast<unsigned char>(panel.name[0]))))
                    : panel.icon;
                const ImVec2 text_size = ImGui::CalcTextSize(label.c_str());
                auto ink = cyxwiz::ui::InterfaceIconColor(cyxwiz::appearance::PanelTone(panel.group));
                ink.w *= alpha * ((is_visible || is_action || hovered) ? 1.0f : 0.70f);
                draw_list->AddText(ImVec2(icon_min.x + (icon_size - text_size.x) * 0.5f,
                                           icon_min.y + (icon_size - text_size.y) * 0.5f),
                                   ImGui::GetColorU32(ink),
                                   label.c_str());

                if (clicked) {
                    if (panel.visible_ptr) *panel.visible_ptr = !*panel.visible_ptr;
                    if (panel.on_toggle) panel.on_toggle();
                    any_changed = true;
                }
                if ((ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip) || focused) &&
                    ImGui::BeginTooltip()) {
                    const auto title = cyxwiz::menu::PanelLabel(panel.name);
                    ImGui::Text("%s  %s", title.c_str(), panel.shortcut.c_str());
                    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22.0f);
                    ImGui::TextUnformatted(cyxwiz::menu::PanelPurpose(panel.name).c_str());
                    ImGui::PopTextWrapPos();
                    if (!is_action) ImGui::TextDisabled(is_visible ? "Open · Select to hide" : "Closed · Select to show");
                    ImGui::EndTooltip();
                }
            };

            const float list_height = std::max(1.0f, sidebar_height - pinned_height);
            ImGui::BeginChild("##panels", ImVec2(sidebar_width, list_height));
            draw_list = ImGui::GetWindowDrawList();
            float y = ImGui::GetCursorScreenPos().y + edge_pad;
            std::string group;
            bool first = true;
            for (auto& panel : panels_) {
                if (!panel.visible_ptr) continue;
                if (!first && panel.group != group) {
                    const float line_y = y + (group_gap - 1.0f) * 0.5f;
                    draw_list->AddLine(ImVec2(x + 2.0f, line_y), ImVec2(x + icon_size - 2.0f, line_y),
                                       themed(ImGuiCol_Separator));
                    y += group_gap;
                }
                group = panel.group;
                first = false;
                draw_toggle(panel, y);
                y += icon_size + icon_gap;
            }

            ImGui::EndChild();
            draw_list = ImGui::GetWindowDrawList();
            if (actions > 0) {
                y = sidebar_pos.y + list_height + icon_gap;
                draw_list->AddLine(ImVec2(x, y - icon_gap), ImVec2(x + icon_size, y - icon_gap),
                                   themed(ImGuiCol_Separator));
                for (auto& panel : panels_) {
                    if (panel.visible_ptr) continue;
                    draw_toggle(panel, y);
                    y += icon_size + icon_gap;
                }
            }

            // Right-click: side and auto-hide
            if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && io.MouseClicked[1]) {
                ImGui::OpenPopup("##SidebarContextMenu");
            }
            if (ImGui::BeginPopup("##SidebarContextMenu")) {
                ImGui::TextDisabled("Sidebar side");
                ImGui::Separator();
                if (ImGui::MenuItem("Left", nullptr, sidebar_position_ == SidebarPosition::Left)) {
                    SetSidebarOnLeft(true);  // saved Engine-wide
                }
                if (ImGui::MenuItem("Right", nullptr, sidebar_position_ == SidebarPosition::Right)) {
                    SetSidebarOnLeft(false);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Auto-hide", nullptr, sidebar_auto_hide_)) {
                    sidebar_auto_hide_ = !sidebar_auto_hide_;
                }
                if (ImGui::MenuItem("Hide sidebar")) {
                    sidebar_position_ = SidebarPosition::Hidden;
                }
                ImGui::EndPopup();
            }
        }
    }
    ImGui::End();

    ImGui::PopStyleColor(1);
    ImGui::PopStyleVar(4);

    return any_changed;
}

}  // namespace gui
