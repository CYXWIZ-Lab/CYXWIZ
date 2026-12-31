#include "ui_buttons.h"
#include "ui_tokens.h"

#include <imgui.h>
#include <algorithm>
#include <cfloat>
#include <vector>
#include <imgui_internal.h>

namespace cyxwiz::ui {
namespace {

// Colours come from the shared tokens (ui_tokens.h): one light/dark
// decision, the theme's accent and Button fills, theme-derived neutrals. Refreshed at the
// start of every button call.
ImVec4 kPrimary, kPrimaryHover, kPrimaryActive;
ImVec4 kSecondary, kSecondaryHover, kSecondaryActive, kText, kLink, kLinkHover;
ImVec4 kDanger, kDangerHover, kChipBg, kChipText, kChipTextHover;

// The surface a button sits on: a child window's own opaque fill (a card on
// bg_panel or bg_raised), else the window's. A fill one step off the window
// is the card's own tone on a lighter card, and the button disappears.
ImVec4 Surface(const Tokens& t) {
    const ImGuiWindow* window = ImGui::GetCurrentWindowRead();
    const ImVec4 child = ImGui::GetStyleColorVec4(ImGuiCol_ChildBg);
    if (window && (window->Flags & ImGuiWindowFlags_ChildWindow) && child.w > 0.99f) return child;
    return t.bg_window;
}

void RefreshColors() {
    const Tokens& t = CurrentTokens();
    const ImVec4 ink = t.light ? ImVec4(0, 0, 0, 1) : ImVec4(1, 1, 1, 1);
    kPrimary = t.accent;
    kPrimaryHover = t.accent_hover;
    kPrimaryActive = t.accent_active;
    // No outlines on buttons (owner rule 2026-10-01): a secondary button is the
    // theme's Button fill (a step off the window, ButtonFills; the Theme
    // Editor's Buttons rows change it), stronger on hover. On a card with its
    // own fill it is the same step off the card, so it stands off the card.
    const ImVec4 surface = Surface(t);
    const bool on_card = surface.x != t.bg_window.x || surface.y != t.bg_window.y || surface.z != t.bg_window.z;
    if (on_card) {
        ButtonFills(surface, &kSecondary, &kSecondaryHover, &kSecondaryActive);
    } else {
        const ImGuiStyle& style = ImGui::GetStyle();
        kSecondary = WithAlpha(style.Colors[ImGuiCol_Button], 1.0f);
        kSecondaryHover = WithAlpha(style.Colors[ImGuiCol_ButtonHovered], 1.0f);
        kSecondaryActive = WithAlpha(style.Colors[ImGuiCol_ButtonActive], 1.0f);
    }
    kText = t.text_bright;
    kLink = t.accent_text;
    kLinkHover = t.light ? t.accent : Mix(t.accent_text, ink, 0.35f);
    kDanger = t.error;
    kDangerHover = Mix(t.bg_window, t.error, t.light ? 0.15f : 0.25f);
    kChipBg = t.bg_raised;
    kChipText = Mix(t.text, t.text_dim, 0.30f);
    kChipTextHover = t.text_bright;
}
constexpr float kRounding = 6.0f;

ImVec2 Padding(ButtonSize size) {
    return size == ButtonSize::Small ? ImVec2(10.0f, 4.0f) : ImVec2(16.0f, 8.0f);
}

void ReasonTooltip(bool enabled, const char* reason) {
    if (!enabled && reason && *reason &&
        ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", reason);
    }
}

bool Styled(const char* label, bool enabled, const char* reason, ButtonSize size,
            const ImVec4& fill, const ImVec4& hover, const ImVec4& active,
            const ImVec4& text, float width = 0.0f) {
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, kRounding);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, Padding(size));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_Button, fill);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, active);
    ImGui::PushStyleColor(ImGuiCol_Text, text);
    if (!enabled) ImGui::BeginDisabled();
    const bool clicked = ImGui::Button(label, ImVec2(width, 0.0f));
    if (!enabled) ImGui::EndDisabled();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(3);
    ReasonTooltip(enabled, reason);
    return clicked && enabled;
}

}  // namespace

bool PrimaryButton(const char* label, bool enabled, const char* disabled_reason,
                   ButtonSize size, float width) {
    RefreshColors();
    return Styled(label, enabled, disabled_reason, size, kPrimary, kPrimaryHover,
                  kPrimaryActive, CurrentTokens().on_accent, width);
}

bool SecondaryButton(const char* label, bool enabled, const char* disabled_reason,
                     ButtonSize size, float width) {
    RefreshColors();
    return Styled(label, enabled, disabled_reason, size, kSecondary, kSecondaryHover, kSecondaryActive, kText, width);
}

bool DangerButton(const char* label, bool enabled, const char* disabled_reason,
                  ButtonSize size) {
    RefreshColors();
    // Red text, a red tint on hover; no outline.
    return Styled(label, enabled, disabled_reason, size, ImVec4(0, 0, 0, 0), kDangerHover, kDangerHover, kDanger);
}

bool GhostButton(const char* label, bool enabled, const char* disabled_reason, bool on, ButtonSize size,
                 const ImVec4* text) {
    RefreshColors();
    return Styled(label, enabled, disabled_reason, size, on ? kSecondary : ImVec4(0, 0, 0, 0), kSecondaryHover,
                  kSecondaryActive, text ? *text : kText);
}

float StatusPillWidth(const char* text) {
    return ImGui::CalcTextSize(text, nullptr, true).x + 12.0f + 8.0f + 8.0f + 12.0f;
}

bool StatusPill(const char* id, const char* text, const ImVec4& dot) {
    RefreshColors();
    const float height = ImGui::GetFrameHeight();
    const float width = StatusPillWidth(text);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pos, ImVec2(pos.x + width, pos.y + height), ImGui::GetColorU32(hovered ? kSecondaryHover : kChipBg),
                      height * 0.5f);
    dl->AddCircleFilled(ImVec2(pos.x + 16.0f, pos.y + height * 0.5f), 4.0f, ImGui::GetColorU32(dot));
    dl->AddText(ImVec2(pos.x + 28.0f, pos.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                ImGui::GetColorU32(hovered ? kChipTextHover : kChipText), text, ImGui::FindRenderedTextEnd(text));
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

bool InlineLink(const char* label) {
    const bool clicked = ImGui::TextLink(label);
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

bool LinkButton(const char* label, bool enabled) {
    RefreshColors();
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f, 4.0f));
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_Text, kLink);
    if (!enabled) ImGui::BeginDisabled();
    // Its padding is smaller than a filled button's: beside one on the same
    // line, the text sits on that button's baseline, not 4 px above it.
    const bool clicked = ImGui::ButtonEx(label, ImVec2(0.0f, 0.0f), ImGuiButtonFlags_AlignTextBaseLine);
    if (!enabled) ImGui::EndDisabled();
    const bool hovered = ImGui::IsItemHovered();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar();
    if (hovered && enabled) {
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(min.x + 2.0f, max.y - 3.0f), ImVec2(max.x - 2.0f, max.y - 3.0f),
            ImGui::GetColorU32(kLinkHover));
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }
    return clicked && enabled;
}

float ToggleChipWidth(const char* label, const char* count) {
    const float gap = 5.0f;
    return ImGui::CalcTextSize(label, nullptr, true).x + gap +
           ImGui::CalcTextSize(count).x + 18.0f;
}

bool ToggleChip(const char* id, const char* label, const char* count, bool on,
                unsigned int accent_rgba, bool emphasise) {
    RefreshColors();
    const float height = ImGui::GetFrameHeight() - 2.0f;
    const float width = ToggleChipWidth(label, count);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 max(pos.x + width, pos.y + height);
    const float alpha = on ? 1.0f : 0.45f;
    const ImVec4 fill = hovered ? kSecondaryHover : kChipBg;
    const auto faded = [alpha](ImVec4 color) {
        color.w *= alpha;
        return ImGui::GetColorU32(color);
    };
    dl->AddRectFilled(pos, max, faded(fill), height * 0.5f);
    // Emphasis is a red tint, not an outline (no outlines on buttons).
    if (emphasise && on) dl->AddRectFilled(pos, max, ImGui::GetColorU32(WithAlpha(Mix(CurrentTokens().bg_window, kDanger, 0.45f), 0.55f)), height * 0.5f);
    ImVec4 accent = ImGui::ColorConvertU32ToFloat4(accent_rgba);
    accent.w *= alpha;
    const float text_y = pos.y + (height - ImGui::GetTextLineHeight()) * 0.5f;
    const ImVec2 label_size = ImGui::CalcTextSize(label, nullptr, true);
    const char* label_end = ImGui::FindRenderedTextEnd(label);
    dl->AddText(ImVec2(pos.x + 9.0f, text_y), ImGui::GetColorU32(accent), label, label_end);
    const ImVec4 count_color = emphasise && on ? accent : WithAlpha(CurrentTokens().text_dim, alpha);
    dl->AddText(ImVec2(pos.x + 9.0f + label_size.x + 5.0f, text_y),
                ImGui::GetColorU32(count_color), count);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

float FilterChipWidth(const char* label, const char* count) {
    return ImGui::CalcTextSize(label, nullptr, true).x + 5.0f + ImGui::CalcTextSize(count).x + 20.0f;
}

bool FilterChip(const char* id, const char* label, const char* count, bool chosen, const ImVec4* label_colour) {
    RefreshColors();
    const ui::Tokens& t = ui::CurrentTokens();
    const float height = ImGui::GetFrameHeight() - 2.0f;
    const float width = FilterChipWidth(label, count);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // Chosen: the one selection look (selection wash, accent text tint).
    const ImVec4 fill = chosen ? t.selection : (hovered ? kSecondaryHover : ui::WithAlpha(t.text, 0.05f));
    dl->AddRectFilled(pos, ImVec2(pos.x + width, pos.y + height), ImGui::GetColorU32(fill), height * 0.5f);
    const float text_y = pos.y + (height - ImGui::GetTextLineHeight()) * 0.5f;
    const char* label_end = ImGui::FindRenderedTextEnd(label);
    dl->AddText(ImVec2(pos.x + 10.0f, text_y), ImGui::GetColorU32(label_colour ? *label_colour : chosen ? t.accent_text : t.text),
                label, label_end);
    dl->AddText(ImVec2(pos.x + 10.0f + ImGui::CalcTextSize(label, nullptr, true).x + 5.0f, text_y),
                ImGui::GetColorU32(t.text_dim), count);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

float JobTabWidth(const char* label, const char* caption) {
    const float small = ImGui::GetFontSize() * 0.85f;
    return std::max(ImGui::CalcTextSize(label, nullptr, true).x, ImGui::GetFont()->CalcTextSizeA(small, FLT_MAX, 0.0f, caption).x) +
           24.0f;
}

bool JobTab(const char* id, const char* label, const char* caption, bool chosen) {
    RefreshColors();
    const ui::Tokens& t = ui::CurrentTokens();
    ImFont* font = ImGui::GetFont();
    const float small = ImGui::GetFontSize() * 0.85f;
    const ImVec2 name = ImGui::CalcTextSize(label, nullptr, true);
    const float natural = JobTabWidth(label, caption);
    const float width = std::min(natural, std::max(25.0f, ImGui::GetContentRegionAvail().x));
    const float wrap = width < natural ? width - 24.0f : 0.0f;
    const ImVec2 sub = font->CalcTextSizeA(small, FLT_MAX, wrap, caption);
    const float height = name.y + sub.y + 14.0f;
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (hovered && !chosen) dl->AddRectFilled(pos, ImVec2(pos.x + width, pos.y + height), ImGui::GetColorU32(ui::WithAlpha(t.text, 0.04f)), 4.0f);
    dl->AddText(ImVec2(pos.x + 12.0f, pos.y + 5.0f), ImGui::GetColorU32(chosen ? t.text_bright : t.text_dim), label,
                ImGui::FindRenderedTextEnd(label));
    dl->AddText(font, small, ImVec2(pos.x + 12.0f, pos.y + 6.0f + name.y), ImGui::GetColorU32(t.text_faint),
                caption, nullptr, wrap);
    // The one line that means something: which job is open.
    if (chosen) dl->AddRectFilled(ImVec2(pos.x + 6.0f, pos.y + height - 2.0f), ImVec2(pos.x + width - 6.0f, pos.y + height),
                                  ImGui::GetColorU32(t.accent));
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

float ChipButtonWidth(const char* label, bool swatch) {
    return ImGui::CalcTextSize(label, nullptr, true).x + 22.0f + (swatch ? 14.0f : 0.0f);
}

bool ChipButton(const char* label, unsigned int swatch) {
    RefreshColors();
    const float natural = ChipButtonWidth(label, swatch != 0);
    const float width = std::max(1.0f, std::min(natural, ImGui::GetContentRegionAvail().x));
    const float wrap = width < natural ? std::max(1.0f, width - (swatch ? 36.0f : 22.0f)) : 0.0f;
    const float text_height = ImGui::CalcTextSize(label, nullptr, true, wrap).y;
    const float height = ImGui::GetFrameHeight() - 2.0f + text_height - ImGui::GetTextLineHeight();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(label, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 max(pos.x + width, pos.y + height);
    dl->AddRectFilled(pos, max,
                      ImGui::GetColorU32(hovered ? kSecondaryHover : kChipBg),
                      height * 0.5f);
    float text_x = pos.x + 11.0f;
    if (swatch != 0) {
        const float side = 8.0f;
        const float y = pos.y + (height - side) * 0.5f;
        dl->AddRectFilled(ImVec2(text_x, y), ImVec2(text_x + side, y + side), swatch, 2.0f);
        text_x += 14.0f;
    }
    const char* end = ImGui::FindRenderedTextEnd(label);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(text_x, pos.y + (height - text_height) * 0.5f),
                ImGui::GetColorU32(hovered ? kChipTextHover : kChipText),
                label, end, wrap);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

bool PickerButton(const char* id, const char* word, unsigned int dot, bool open, float width) {
    RefreshColors();
    const float height = ImGui::GetFrameHeight();
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    const ImVec2 max(pos.x + width, pos.y + height);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pos, max, ImGui::GetColorU32(ImGui::IsItemActive() ? kSecondaryActive : hovered || open ? kSecondaryHover : kSecondary), kRounding);
    const float middle = pos.y + height * 0.5f;
    const float radius = line * 0.3f;
    dl->AddCircleFilled(ImVec2(pos.x + 10.0f + radius, middle), radius, dot);
    const float text_x = pos.x + 18.0f + radius * 2.0f;
    const float half = line * 0.28f;
    const float right = max.x - 10.0f - half * 2.0f;
    ImGui::PushStyleColor(ImGuiCol_Text, kText);
    ImGui::RenderTextEllipsis(dl, ImVec2(text_x, middle - line * 0.5f), ImVec2(right - 6.0f, max.y), right - 6.0f, right - 6.0f, word, nullptr, nullptr);
    ImGui::PopStyleColor();
    const float tip = open ? -half * 0.5f : half * 0.5f;
    dl->AddLine(ImVec2(right, middle - tip), ImVec2(right + half, middle + tip), ImGui::GetColorU32(kChipText), 1.5f);
    dl->AddLine(ImVec2(right + half, middle + tip), ImVec2(right + half * 2.0f, middle - tip), ImGui::GetColorU32(kChipText), 1.5f);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

bool SegmentedControl(const char* id, const char* const* labels, int count, int* selected, float room) {
    RefreshColors();
    ImGui::PushID(id);
    // One item to its line: placing the segments by hand would forget the
    // height of a taller item before them, and the next line would cover it.
    ImGui::BeginGroup();
    const float height = ImGui::GetFrameHeight();
    const ImVec2 start = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    bool changed = false;
    // One tinted track a row; the chosen segment is filled. No outlines or
    // dividers. Segments that do not fit the space left flow onto another row,
    // so nothing is cut off at a narrow cell's edge.
    const float avail = room > 0.0f ? room : ImGui::GetContentRegionAvail().x;
    const size_t n = static_cast<size_t>(std::max(count, 0));
    std::vector<float> widths(n);
    std::vector<int> row_of(n);
    std::vector<float> row_width(1, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        widths[i] = ImGui::CalcTextSize(labels[i], nullptr, true).x + 24.0f;
        if (avail > 0.0f && row_width.back() > 0.0f && row_width.back() + widths[i] > avail) row_width.push_back(0.0f);
        row_of[i] = static_cast<int>(row_width.size()) - 1;
        row_width.back() += widths[i];
    }
    const float row_step = height + ImGui::GetStyle().ItemSpacing.y;
    for (size_t r = 0; r < row_width.size(); ++r) {
        const float y = start.y + row_step * static_cast<float>(r);
        dl->AddRectFilled(ImVec2(start.x, y), ImVec2(start.x + row_width[r], y + height), ImGui::GetColorU32(kSecondary),
                          kRounding);
    }
    float x = start.x;
    for (size_t i = 0; i < n; ++i) {
        const bool row_first = i == 0 || row_of[i] != row_of[i - 1];
        const bool row_last = i + 1 == n || row_of[i + 1] != row_of[i];
        if (row_first) x = start.x;
        const float y = start.y + row_step * static_cast<float>(row_of[i]);
        const float width = widths[i];
        ImGui::SetCursorScreenPos(ImVec2(x, y));
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::InvisibleButton("##segment", ImVec2(width, height)) && *selected != static_cast<int>(i)) {
            *selected = static_cast<int>(i);
            changed = true;
        }
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();
        const bool on = *selected == static_cast<int>(i);
        const ImVec2 min(x, y);
        const ImVec2 max(x + width, y + height);
        ImDrawFlags corners = ImDrawFlags_RoundCornersNone;
        if (row_first) corners |= ImDrawFlags_RoundCornersLeft;
        if (row_last) corners |= ImDrawFlags_RoundCornersRight;
        if (on || hovered) {
            const ImVec4 fill = on ? ImVec4(kPrimary.x, kPrimary.y, kPrimary.z, 0.85f) : kSecondaryHover;
            dl->AddRectFilled(min, max, ImGui::GetColorU32(fill), kRounding, corners);
        }
        const ImVec2 text = ImGui::CalcTextSize(labels[i], nullptr, true);
        dl->AddText(ImVec2(x + (width - text.x) * 0.5f, y + (height - text.y) * 0.5f),
                    ImGui::GetColorU32(on ? ImVec4(1, 1, 1, 1) : kText), labels[i],
                    ImGui::FindRenderedTextEnd(labels[i]));
        if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        x += width;
    }
    ImGui::SetCursorScreenPos(start);
    const float widest = *std::max_element(row_width.begin(), row_width.end());
    ImGui::Dummy(ImVec2(widest, row_step * static_cast<float>(row_width.size() - 1) + height));
    ImGui::EndGroup();
    ImGui::PopID();
    return changed;
}

float SegmentedControlWidth(const char* const* labels, int count) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) total += ImGui::CalcTextSize(labels[i], nullptr, true).x + 24.0f;
    return total;
}

namespace {

constexpr float kStepPadX = 9.0f;
constexpr float kStepChipPadX = 7.0f;
constexpr float kStepDot = 8.0f;

float StepLabelWidth(const char* label) {
    return label && *label ? ImGui::CalcTextSize(label, nullptr, true).x + kStepPadX * 2.0f : 0.0f;
}

float StepChipWidth(const char* status) {
    return status && *status ? ImGui::CalcTextSize(status, nullptr, true).x + kStepChipPadX * 2.0f + 6.0f
                             : kStepDot + 16.0f;
}

}  // namespace

float StepButtonWidth(const char* label, const char* status) {
    return StepLabelWidth(label) + StepChipWidth(status);
}

StepPart StepButton(const char* id, const char* label, const char* status, const ImVec4& tone,
                    const char* label_tooltip, const char* status_tooltip) {
    RefreshColors();
    ImGui::PushID(id);
    const float height = ButtonHeight(ButtonSize::Small);
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const float label_w = StepLabelWidth(label);
    const float chip_w = StepChipWidth(status);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    StepPart clicked = StepPart::None;

    // One filled shape; the part under the pointer is lighter.
    ImGui::SetCursorScreenPos(start);
    const bool label_clicked = label_w > 0.0f && ImGui::InvisibleButton("##label", ImVec2(label_w, height));
    const bool label_hovered = label_w > 0.0f && ImGui::IsItemHovered();
    if (label_hovered && label_tooltip && *label_tooltip) ImGui::SetTooltip("%s", label_tooltip);
    ImGui::SetCursorScreenPos(ImVec2(start.x + label_w, start.y));
    const bool chip_clicked = ImGui::InvisibleButton("##status", ImVec2(chip_w, height));
    const bool chip_hovered = ImGui::IsItemHovered();
    if (chip_hovered && status_tooltip && *status_tooltip) ImGui::SetTooltip("%s", status_tooltip);
    if (label_clicked) clicked = StepPart::Label;
    if (chip_clicked) clicked = StepPart::Status;

    const ImVec2 end(start.x + label_w + chip_w, start.y + height);
    dl->AddRectFilled(start, end, ImGui::GetColorU32(kSecondary), kRounding);
    if (label_hovered)
        dl->AddRectFilled(start, ImVec2(start.x + label_w, end.y), ImGui::GetColorU32(kSecondaryHover), kRounding,
                          ImDrawFlags_RoundCornersLeft);
    if (chip_hovered)
        dl->AddRectFilled(ImVec2(start.x + label_w, start.y), end, ImGui::GetColorU32(kSecondaryHover), kRounding,
                          label_w > 0.0f ? ImDrawFlags_RoundCornersRight : ImDrawFlags_RoundCornersAll);
    const float text_y = start.y + (height - ImGui::GetTextLineHeight()) * 0.5f;
    if (label_w > 0.0f)
        dl->AddText(ImVec2(start.x + kStepPadX, text_y), ImGui::GetColorU32(kText), label,
                    ImGui::FindRenderedTextEnd(label));
    const float chip_x = start.x + label_w;
    if (status && *status) {
        const ImVec2 text = ImGui::CalcTextSize(status, nullptr, true);
        const ImVec2 pill_min(chip_x + 3.0f, start.y + (height - text.y) * 0.5f - 2.0f);
        const ImVec2 pill_max(chip_x + chip_w - 3.0f, pill_min.y + text.y + 4.0f);
        dl->AddRectFilled(pill_min, pill_max, ImGui::GetColorU32(ImVec4(tone.x, tone.y, tone.z, 0.18f)),
                          (pill_max.y - pill_min.y) * 0.5f);
        dl->AddText(ImVec2(pill_min.x + kStepChipPadX, text_y), ImGui::GetColorU32(tone), status,
                    ImGui::FindRenderedTextEnd(status));
    } else {
        dl->AddCircleFilled(ImVec2(chip_x + chip_w * 0.5f, start.y + height * 0.5f), kStepDot * 0.5f,
                            ImGui::GetColorU32(tone));
    }
    if (label_hovered || chip_hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImGui::SetCursorScreenPos(start);
    ImGui::Dummy(ImVec2(end.x - start.x, height));
    ImGui::PopID();
    return clicked;
}

float ButtonWidth(const char* label, ButtonSize size) {
    return ImGui::CalcTextSize(label, nullptr, true).x + Padding(size).x * 2.0f + 2.0f;
}

float ButtonHeight(ButtonSize size) {
    return ImGui::GetTextLineHeight() + Padding(size).y * 2.0f;
}

void NextInRow(const char* label, ButtonSize size, bool link) {
    const float width = link ? ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f
                             : ButtonWidth(label, size);
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x < width) ImGui::NewLine();
}

bool RunTab(const char* id, const char* label, const char* sub, const ImVec4& dot, bool active) {
    const Tokens& t = CurrentTokens();
    const ImVec2 pad(10.0f, 5.0f);
    const float dot_space = 14.0f;
    const ImVec2 label_size = ImGui::CalcTextSize(label);
    const bool has_sub = sub && sub[0];
    const ImVec2 sub_size = has_sub ? ImGui::CalcTextSize(sub) : ImVec2(0.0f, 0.0f);
    const float gap = has_sub ? t.space_md : 0.0f;
    const ImVec2 size(pad.x * 2.0f + dot_space + label_size.x + gap + sub_size.x, label_size.y + pad.y * 2.0f);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool pressed = ImGui::InvisibleButton(id, size);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec4 fill = active ? t.bg_raised : WithAlpha(t.text, hovered ? 0.07f : 0.04f);
    draw->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), ImGui::GetColorU32(fill), t.rounding_button);
    if (active) {
        draw->AddRectFilled(ImVec2(pos.x + 6.0f, pos.y + size.y - 2.0f), ImVec2(pos.x + size.x - 6.0f, pos.y + size.y),
                            ImGui::GetColorU32(t.accent), 1.0f);
    }
    draw->AddCircleFilled(ImVec2(pos.x + pad.x + 4.0f, pos.y + size.y * 0.5f), 4.0f, ImGui::GetColorU32(dot));
    const float x = pos.x + pad.x + dot_space;
    draw->AddText(ImVec2(x, pos.y + pad.y), ImGui::GetColorU32(active ? t.text : t.text_dim), label);
    if (has_sub) draw->AddText(ImVec2(x + label_size.x + gap, pos.y + pad.y), ImGui::GetColorU32(t.text_faint), sub);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return pressed;
}

}  // namespace cyxwiz::ui
