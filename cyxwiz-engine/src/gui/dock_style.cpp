#include "dock_style.h"
#include <algorithm>
#include <spdlog/spdlog.h>

namespace gui {

// Global dock style instance
static DockStyle g_dock_style;

DockStyle& GetDockStyle() {
    return g_dock_style;
}

DockStyle::DockStyle() {
    // Apply Unreal Engine preset by default
    ApplyUnrealEnginePreset();
}

void DockStyle::ApplyPreset(DockStylePreset preset) {
    current_preset_ = preset;

    switch (preset) {
        case DockStylePreset::UnrealEngine:
            ApplyUnrealEnginePreset();
            break;
        case DockStylePreset::Unity:
            ApplyUnityPreset();
            break;
        case DockStylePreset::VSCode:
            ApplyVSCodePreset();
            break;
        case DockStylePreset::Blender:
            ApplyBlenderPreset();
            break;
        case DockStylePreset::Default:
        default:
            // Reset to default ImGui style
            style_ = DockTabStyle{};
            break;
    }

    ApplyToImGui();
}

void DockStyle::SetStyle(const DockTabStyle& style) {
    style_ = style;
    ApplyToImGui();
}

void DockStyle::ApplyToImGui() {
    ImGuiStyle& imgui_style = ImGui::GetStyle();

    // Apply tab styling
    imgui_style.TabRounding = style_.tab_rounding;
    imgui_style.TabBorderSize = style_.show_tab_separator ? style_.tab_separator_width : 0.0f;

    // Tab close button visibility (ImGui 1.91.9+ API)
    if (style_.show_close_button) {
        imgui_style.TabCloseButtonMinWidthSelected = 0.0f;      // Show on hover when selected
        imgui_style.TabCloseButtonMinWidthUnselected = style_.tab_min_width;  // Show on hover if wide enough
    } else {
        imgui_style.TabCloseButtonMinWidthSelected = FLT_MAX;   // Never show
        imgui_style.TabCloseButtonMinWidthUnselected = FLT_MAX; // Never show
    }

    // Tab colors
    imgui_style.Colors[ImGuiCol_Tab] = style_.tab_bg;
    imgui_style.Colors[ImGuiCol_TabHovered] = style_.tab_bg_hovered;
    imgui_style.Colors[ImGuiCol_TabActive] = style_.tab_bg_active;
    imgui_style.Colors[ImGuiCol_TabUnfocused] = style_.tab_bg_unfocused;
    imgui_style.Colors[ImGuiCol_TabUnfocusedActive] = style_.tab_bg_active;

    // Docking colors
    imgui_style.Colors[ImGuiCol_DockingEmptyBg] = style_.dock_bg;

    // Tab separator (uses border color)
    if (style_.show_tab_separator) {
        imgui_style.Colors[ImGuiCol_Border] = style_.tab_separator_color;
    }

    spdlog::debug("Applied dock style to ImGui");
}

void DockStyle::ApplyUnrealEnginePreset() {
    // Unreal Engine 5 style
    // - Very flat, minimal tabs
    // - Orange accent for active tab indicator
    // - Dark gray colors

    style_.tab_bar_height = 26.0f;
    style_.tab_rounding = 0.0f;  // Completely flat
    style_.tab_min_width = 100.0f;
    style_.tab_max_width = 250.0f;
    style_.tab_padding_x = 12.0f;
    style_.tab_padding_y = 5.0f;

    // Active indicator (the orange line at the top of active tab)
    style_.show_active_indicator = true;
    style_.active_indicator_height = 2.0f;
    style_.active_indicator_color = ImVec4(1.0f, 0.55f, 0.0f, 1.0f);  // Unreal orange

    // Close button
    style_.show_close_button = true;
    style_.close_button_size = 14.0f;
    style_.close_button_padding = 4.0f;

    // Tab colors - dark grays like Unreal
    style_.tab_bg = ImVec4(0.14f, 0.14f, 0.14f, 1.0f);             // Inactive tab
    style_.tab_bg_hovered = ImVec4(0.20f, 0.20f, 0.20f, 1.0f);     // Hovered
    style_.tab_bg_active = ImVec4(0.24f, 0.24f, 0.24f, 1.0f);      // Active tab
    style_.tab_bg_unfocused = ImVec4(0.12f, 0.12f, 0.12f, 1.0f);   // Unfocused window
    style_.tab_text = ImVec4(0.60f, 0.60f, 0.60f, 1.0f);           // Inactive text
    style_.tab_text_active = ImVec4(0.95f, 0.95f, 0.95f, 1.0f);    // Active text

    // Tab separator
    style_.show_tab_separator = false;  // Unreal doesn't show separators
    style_.tab_separator_width = 1.0f;
    style_.tab_separator_color = ImVec4(0.08f, 0.08f, 0.08f, 1.0f);

    // Dock area - Minimal borders for clean look
    style_.dock_bg = ImVec4(0.10f, 0.10f, 0.10f, 1.0f);
    style_.dock_border = ImVec4(0.12f, 0.12f, 0.12f, 0.0f);  // Transparent border
    style_.dock_border_size = 0.0f;  // No dock borders
    style_.dock_splitter_size = 2.0f;  // Thinner splitter

    // Overflow
    style_.show_overflow_button = true;
    style_.overflow_button_color = ImVec4(0.50f, 0.50f, 0.50f, 1.0f);
}

void DockStyle::ApplyUnityPreset() {
    // Unity Editor style
    // - Slightly rounded tabs
    // - Blue accent

    style_.tab_bar_height = 22.0f;
    style_.tab_rounding = 4.0f;
    style_.tab_min_width = 80.0f;
    style_.tab_max_width = 200.0f;
    style_.tab_padding_x = 10.0f;
    style_.tab_padding_y = 4.0f;

    style_.show_active_indicator = true;
    style_.active_indicator_height = 2.0f;
    style_.active_indicator_color = ImVec4(0.22f, 0.55f, 0.92f, 1.0f);  // Unity blue

    style_.show_close_button = true;
    style_.close_button_size = 12.0f;
    style_.close_button_padding = 4.0f;

    style_.tab_bg = ImVec4(0.22f, 0.22f, 0.22f, 1.0f);
    style_.tab_bg_hovered = ImVec4(0.28f, 0.28f, 0.28f, 1.0f);
    style_.tab_bg_active = ImVec4(0.32f, 0.32f, 0.32f, 1.0f);
    style_.tab_bg_unfocused = ImVec4(0.18f, 0.18f, 0.18f, 1.0f);
    style_.tab_text = ImVec4(0.65f, 0.65f, 0.65f, 1.0f);
    style_.tab_text_active = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);

    style_.show_tab_separator = true;
    style_.tab_separator_width = 1.0f;
    style_.tab_separator_color = ImVec4(0.15f, 0.15f, 0.15f, 1.0f);

    style_.dock_bg = ImVec4(0.16f, 0.16f, 0.16f, 1.0f);
    style_.dock_border = ImVec4(0.12f, 0.12f, 0.12f, 1.0f);
    style_.dock_border_size = 1.0f;
    style_.dock_splitter_size = 3.0f;

    style_.show_overflow_button = true;
    style_.overflow_button_color = ImVec4(0.50f, 0.50f, 0.50f, 1.0f);
}

void DockStyle::ApplyVSCodePreset() {
    // VS Code style
    // - Sharp edges, no rounding
    // - Activity bar accent

    style_.tab_bar_height = 35.0f;
    style_.tab_rounding = 0.0f;
    style_.tab_min_width = 120.0f;
    style_.tab_max_width = 300.0f;
    style_.tab_padding_x = 16.0f;
    style_.tab_padding_y = 8.0f;

    style_.show_active_indicator = true;
    style_.active_indicator_height = 1.0f;
    style_.active_indicator_color = ImVec4(0.0f, 0.48f, 0.80f, 1.0f);  // VS Code blue

    style_.show_close_button = true;
    style_.close_button_size = 14.0f;
    style_.close_button_padding = 6.0f;

    style_.tab_bg = ImVec4(0.15f, 0.15f, 0.15f, 1.0f);
    style_.tab_bg_hovered = ImVec4(0.20f, 0.20f, 0.20f, 1.0f);
    style_.tab_bg_active = ImVec4(0.12f, 0.12f, 0.12f, 1.0f);  // Active is darker in VS Code
    style_.tab_bg_unfocused = ImVec4(0.18f, 0.18f, 0.18f, 1.0f);
    style_.tab_text = ImVec4(0.55f, 0.55f, 0.55f, 1.0f);
    style_.tab_text_active = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);

    style_.show_tab_separator = true;
    style_.tab_separator_width = 1.0f;
    style_.tab_separator_color = ImVec4(0.10f, 0.10f, 0.10f, 1.0f);

    style_.dock_bg = ImVec4(0.12f, 0.12f, 0.12f, 1.0f);
    style_.dock_border = ImVec4(0.08f, 0.08f, 0.08f, 1.0f);
    style_.dock_border_size = 0.0f;
    style_.dock_splitter_size = 4.0f;

    style_.show_overflow_button = true;
    style_.overflow_button_color = ImVec4(0.50f, 0.50f, 0.50f, 1.0f);
}

void DockStyle::ApplyBlenderPreset() {
    // Blender style
    // - Very compact
    // - Rounded tabs

    style_.tab_bar_height = 20.0f;
    style_.tab_rounding = 4.0f;
    style_.tab_min_width = 60.0f;
    style_.tab_max_width = 150.0f;
    style_.tab_padding_x = 6.0f;
    style_.tab_padding_y = 2.0f;

    style_.show_active_indicator = false;  // Blender uses background color change
    style_.active_indicator_height = 0.0f;
    style_.active_indicator_color = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

    style_.show_close_button = true;
    style_.close_button_size = 10.0f;
    style_.close_button_padding = 2.0f;

    style_.tab_bg = ImVec4(0.27f, 0.27f, 0.27f, 1.0f);
    style_.tab_bg_hovered = ImVec4(0.35f, 0.35f, 0.35f, 1.0f);
    style_.tab_bg_active = ImVec4(0.40f, 0.40f, 0.40f, 1.0f);
    style_.tab_bg_unfocused = ImVec4(0.22f, 0.22f, 0.22f, 1.0f);
    style_.tab_text = ImVec4(0.75f, 0.75f, 0.75f, 1.0f);
    style_.tab_text_active = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);

    style_.show_tab_separator = false;
    style_.tab_separator_width = 0.0f;
    style_.tab_separator_color = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

    style_.dock_bg = ImVec4(0.22f, 0.22f, 0.22f, 1.0f);
    style_.dock_border = ImVec4(0.18f, 0.18f, 0.18f, 1.0f);
    style_.dock_border_size = 1.0f;
    style_.dock_splitter_size = 2.0f;

    style_.show_overflow_button = true;
    style_.overflow_button_color = ImVec4(0.60f, 0.60f, 0.60f, 1.0f);
}

void DockStyle::RegisterPanel(const std::string& name, const std::string& icon,
                              bool* visible_ptr, std::function<void()> on_toggle,
                              const std::string& group, const std::string& shortcut, bool remembered) {
    // Check if already registered
    auto it = std::find_if(panels_.begin(), panels_.end(),
                           [&name](const PanelVisibility& p) { return p.name == name; });

    if (it != panels_.end()) {
        // Update existing
        it->icon = icon;
        it->visible_ptr = visible_ptr;
        it->on_toggle = on_toggle;
        it->group = group;
        it->shortcut = shortcut;
        it->remembered = remembered;
    } else {
        // Add new
        panels_.push_back({name, icon, visible_ptr, on_toggle, group, shortcut, remembered});
    }
}

void DockStyle::UnregisterPanel(const std::string& name) {
    panels_.erase(
        std::remove_if(panels_.begin(), panels_.end(),
                       [&name](const PanelVisibility& p) { return p.name == name; }),
        panels_.end());
}

void DockStyle::ClearPanels() {
    panels_.clear();
}

void DockStyle::BeginDockNodeOverride() {
    if (style_pushed_) return;

    style_backup_ = ImGui::GetStyle();

    ImGuiStyle& style = ImGui::GetStyle();

    // Override tab styling for dock nodes
    style.TabRounding = style_.tab_rounding;
    style.Colors[ImGuiCol_Tab] = style_.tab_bg;
    style.Colors[ImGuiCol_TabHovered] = style_.tab_bg_hovered;
    style.Colors[ImGuiCol_TabActive] = style_.tab_bg_active;
    style.Colors[ImGuiCol_TabUnfocused] = style_.tab_bg_unfocused;
    style.Colors[ImGuiCol_TabUnfocusedActive] = style_.tab_bg_active;

    style_pushed_ = true;
}

void DockStyle::EndDockNodeOverride() {
    if (!style_pushed_) return;

    ImGui::GetStyle() = style_backup_;
    style_pushed_ = false;
}

bool DockStyle::DrawCloseButton(ImDrawList* draw_list, ImVec2 pos, float size, bool hovered) {
    // Calculate center
    ImVec2 center = ImVec2(pos.x + size * 0.5f, pos.y + size * 0.5f);
    float cross_size = size * 0.3f;

    // Colors
    ImU32 color = hovered ?
                  IM_COL32(255, 255, 255, 255) :
                  IM_COL32(180, 180, 180, 255);

    // Draw background on hover
    if (hovered) {
        draw_list->AddCircleFilled(center, size * 0.4f, IM_COL32(255, 80, 80, 200));
        color = IM_COL32(255, 255, 255, 255);
    }

    // Draw X
    draw_list->AddLine(
        ImVec2(center.x - cross_size, center.y - cross_size),
        ImVec2(center.x + cross_size, center.y + cross_size),
        color, 1.5f);
    draw_list->AddLine(
        ImVec2(center.x + cross_size, center.y - cross_size),
        ImVec2(center.x - cross_size, center.y + cross_size),
        color, 1.5f);

    return hovered;
}

void DockStyle::DrawActiveIndicator(ImDrawList* draw_list, ImVec2 tab_min, ImVec2 tab_max) {
    if (!style_.show_active_indicator) return;

    // Draw indicator at the TOP of the tab (Unreal style)
    ImU32 indicator_color = ImGui::ColorConvertFloat4ToU32(style_.active_indicator_color);

    draw_list->AddRectFilled(
        ImVec2(tab_min.x, tab_min.y),
        ImVec2(tab_max.x, tab_min.y + style_.active_indicator_height),
        indicator_color);
}

void DockStyle::RenderCustomTabBar(ImGuiDockNode* node) {
    if (!node || !node->TabBar) return;

    ImGuiTabBar* tab_bar = node->TabBar;
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    // Get tab bar bounds
    ImRect tab_bar_rect = tab_bar->BarRect;

    // Draw tab bar background
    draw_list->AddRectFilled(
        tab_bar_rect.Min,
        tab_bar_rect.Max,
        ImGui::ColorConvertFloat4ToU32(style_.dock_bg));

    // Draw active tab indicator
    if (tab_bar->VisibleTabId != 0) {
        ImGuiTabItem* active_tab = ImGui::TabBarFindTabByID(tab_bar, tab_bar->VisibleTabId);
        if (active_tab) {
            // Calculate tab position
            ImVec2 tab_min = ImVec2(tab_bar_rect.Min.x + active_tab->Offset, tab_bar_rect.Min.y);
            ImVec2 tab_max = ImVec2(tab_min.x + active_tab->Width, tab_bar_rect.Max.y);

            DrawActiveIndicator(draw_list, tab_min, tab_max);
        }
    }
}

void DockStyle::InstallCustomHandler() {
    ImGuiContext& g = *GImGui;
    g.DockNodeWindowMenuHandler = CustomDockNodeWindowMenuHandler;
    spdlog::debug("Installed custom dock node window menu handler");
}

void DockStyle::CustomDockNodeWindowMenuHandler(ImGuiContext* ctx, ImGuiDockNode* node, ImGuiTabBar* tab_bar) {
    // Custom menu for dock node window button (the hamburger menu)
    // This appears when you click the small triangle/menu button on dock tabs

    (void)ctx;  // Unused parameter

    if (ImGui::BeginPopup("DockNodeWindowMenu")) {
        // Panel visibility toggles
        if (node->Windows.Size > 0) {
            ImGui::TextDisabled("Windows");
            ImGui::Separator();

            for (int i = 0; i < node->Windows.Size; i++) {
                ImGuiWindow* window = node->Windows[i];
                bool is_selected = (tab_bar->VisibleTabId == window->TabId);

                if (ImGui::MenuItem(window->Name, nullptr, is_selected)) {
                    // Focus this window/tab
                    tab_bar->NextSelectedTabId = window->TabId;
                }
            }

            ImGui::Separator();
        }

        // Standard options
        if (ImGui::MenuItem("Close All")) {
            for (int i = 0; i < node->Windows.Size; i++) {
                ImGuiWindow* window = node->Windows[i];
                if (window->HasCloseButton) {
                    // Request close (use DockTabWantClose for docked windows in ImGui 1.91.9+)
                    window->DockTabWantClose = true;
                }
            }
        }

        // Tab bar visibility toggle
        if (!(node->MergedFlags & ImGuiDockNodeFlags_NoTabBar)) {
            if (ImGui::MenuItem(node->IsHiddenTabBar() ? "Show Tab Bar" : "Hide Tab Bar")) {
                node->WantHiddenTabBarToggle = true;
            }
        }

        ImGui::EndPopup();
    }
}

} // namespace gui
