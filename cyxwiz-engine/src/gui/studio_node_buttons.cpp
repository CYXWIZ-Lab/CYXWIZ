#include "studio_node_buttons.h"

#include "icons.h"
#include "interface_icons.h"
#include "ui_tokens.h"

namespace gui::studio_cards {
namespace {
namespace ui = cyxwiz::ui;
using cyxwiz::appearance::IconTone;

struct Button {
    PanelAction action;
    const char* icon;
    IconTone tone;
    const char* title;
    const char* help;
};
constexpr Button buttons[] = {
    {PanelAction::Properties, ICON_FA_SLIDERS, IconTone::Accent, "Properties",
     "Open this node's settings in Properties."},
    {PanelAction::Info, ICON_FA_CIRCLE_INFO, IconTone::Blue, "Info",
     "Read about this node, its inputs and outputs."},
    {PanelAction::Debugger, ICON_FA_BUG, IconTone::Gold, "Debugger",
     "Inspect existing findings in Studio Debugger without starting a run."},
};
constexpr Button menuButton{PanelAction::Menu, "", IconTone::Accent, "Node panels",
                            "Choose Properties, Info or Debugger for this node."};
constexpr char popup[] = "##StudioNodePanels";
} // namespace

void PanelButtons::Begin(uint64_t generation, bool blocked) {
    if (generation_ != generation) menu_ = {};
    generation_ = generation;
    blocked_ = blocked;
    menu_visible_ = captured_ = false;
    hovered_ = action_ = PanelAction::None;
    target_ = -1;
}

void PanelButtons::Draw(int id, const std::string& name, int ordinal, ImVec2 min, ImVec2 max,
                        float height, bool compact, PanelAction active) {
    const ImVec2 top(min.x, max.y - height);
    if (!ImGui::IsRectVisible(top, max) || height < 1 || max.x <= min.x) return;
    const studio::Rect bounds{min.x, min.y, max.x, max.y};
    if (id == menu_.id) {
        menu_visible_ = compact;
        menu_.bounds = bounds;
    }

    const auto& t = ui::CurrentTokens();
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(top, max, ui::ToU32(t.bg_bar), 6, ImDrawFlags_RoundCornersBottom);
    const int count = compact ? 1 : 3;
    const float width = (max.x - min.x) / count;
    ImGui::PushID(static_cast<int>(generation_));
    ImGui::PushID(id);
    for (int i = 0; i < count; ++i) {
        const auto& b = compact ? menuButton : buttons[i];
        ImVec2 p(top.x + i * width, top.y);
        if (active != PanelAction::None && (compact || b.action == active)) {
            const auto tone = active == PanelAction::Debugger ? IconTone::Gold :
                              active == PanelAction::Info ? IconTone::Blue : IconTone::Accent;
            const auto cue = ui::InterfaceIconColor(tone);
            draw->AddRectFilled(p, {p.x + width, max.y}, ui::ToU32(ui::Mix(t.bg_bar, cue, .20f)), 4);
            draw->AddLine({p.x + 2, max.y - 1}, {p.x + width - 2, max.y - 1}, ui::ToU32(cue), 2);
        }
        if (!blocked_) {
            ImGui::SetCursorScreenPos(p);
            ImGui::PushID(static_cast<int>(b.action));
            const bool pressed = ImGui::InvisibleButton("##panel", ImVec2(width, height));
            ImGui::PopID();
            captured_ |= ImGui::IsItemActive();
            if (ImGui::IsItemHovered()) {
                captured_ = true;
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                draw->AddRectFilled(p, ImVec2(p.x + width, max.y), ui::ToU32(t.bg_raised), 6);
                std::string label = name;
                if ((name == "Dense" || name == "ReLU") && ordinal > 0)
                    label += " " + std::to_string(ordinal);
                hover_ = {id, label + " #" + std::to_string(id), bounds};
                hovered_ = b.action;
                if (pressed && ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] <
                                   ImGui::GetIO().MouseDragThreshold * ImGui::GetIO().MouseDragThreshold) {
                    action_ = b.action;
                    target_ = id;
                    if (compact) {
                        menu_ = hover_;
                        menu_visible_ = true;
                    }
                }
            }
        }
        const ImVec2 center(p.x + width * .5f, p.y + height * .5f);
        if (compact) {
            const float radius = std::min({1.8f, width / 11, height / 5});
            for (int dot = -1; dot <= 1; ++dot)
                draw->AddCircleFilled(ImVec2(center.x + dot * radius * 3, center.y), radius,
                                      ImGui::GetColorU32(ImGuiCol_Text));
        } else {
            auto* font = ImGui::GetFont();
            const float size = std::min(16.f, height * .7f);
            const auto extent = font->CalcTextSizeA(size, FLT_MAX, 0, b.icon);
            draw->AddText(font, size, ImVec2(center.x - extent.x * .5f, center.y - extent.y * .5f),
                          ui::ToU32(ui::InterfaceIconColor(b.tone)), b.icon);
        }
    }
    ImGui::PopID();
    ImGui::PopID();
}

void PanelButtons::Finish(studio::Rect canvas, studio::Rect minimap, const std::vector<studio::Rect>& metrics) {
    const auto& style = ImGui::GetStyle();
    if (!ImGui::IsPopupOpen(popup) && hovered_ == PanelAction::None) {
        menu_ = {};
        return;
    }
    const auto search = studio::SearchBox(canvas, minimap, std::max(28.f, ImGui::GetTextLineHeight() + 12.f));
    const Button* tip = nullptr;
    if (action_ == PanelAction::Menu) {
        action_ = PanelAction::None;
        target_ = -1;
        ImGui::OpenPopup(popup);
    }
    if (ImGui::IsPopupOpen(popup)) {
        captured_ = true;
        const float width = std::max(210.f, ImGui::GetFontSize() * 13);
        const float height = 5 * ImGui::GetTextLineHeightWithSpacing() + 2 * style.WindowPadding.y;
        const auto pos = studio::PanelOverlay(canvas, menu_.bounds, minimap, metrics, width, height, search);
        ImGui::SetNextWindowPos(ImVec2(pos.left, pos.top), ImGuiCond_Appearing);
        ImGui::SetNextWindowSize(ImVec2(width, 0));
        if (ImGui::BeginPopup(popup)) {
            if (!menu_visible_) {
                ImGui::CloseCurrentPopup();
            } else {
                ImGui::TextUnformatted(menu_.label.c_str());
                ImGui::Separator();
                for (const auto& b : buttons) {
                    const auto at = ImGui::GetCursorScreenPos();
                    const auto label = std::string("      ") + b.title;
                    const bool selected = ImGui::MenuItem(label.c_str());
                    ImGui::GetWindowDrawList()->AddText(at, ui::ToU32(ui::InterfaceIconColor(b.tone)), b.icon);
                    if (selected) {
                        action_ = b.action;
                        target_ = menu_.id;
                    }
                    if (ImGui::IsItemHovered()) {
                        tip = &b;
                        hover_ = menu_;
                        const auto p = ImGui::GetWindowPos();
                        const auto s = ImGui::GetWindowSize();
                        hover_.bounds = {p.x, p.y, p.x + s.x, p.y + s.y};
                    }
                }
            }
            ImGui::EndPopup();
        }
    } else {
        menu_ = {};
        if (hovered_ == PanelAction::Menu) tip = &menuButton;
        for (const auto& b : buttons)
            if (hovered_ == b.action) tip = &b;
    }
    if (!tip || action_ != PanelAction::None) return;

    const auto title = std::string(tip->title) + "  /  " + hover_.label;
    const float wrap = std::clamp(canvas.right - canvas.left - 32, 140.f, 265.f);
    const auto a = ImGui::CalcTextSize(title.c_str(), nullptr, false, wrap);
    const auto b = ImGui::CalcTextSize(tip->help, nullptr, false, wrap);
    const auto pos = studio::PanelOverlay(canvas, hover_.bounds, minimap, metrics,
        std::max(a.x, b.x) + 2 * style.WindowPadding.x + 4,
        a.y + b.y + style.ItemSpacing.y + 2 * style.WindowPadding.y + 4, search);
    ImGui::SetNextWindowPos(ImVec2(pos.left, pos.top));
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
        ImGui::TextColored(ui::InterfaceIconColor(tip->tone), "%s", title.c_str());
        ImGui::TextUnformatted(tip->help);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}
} // namespace gui::studio_cards
