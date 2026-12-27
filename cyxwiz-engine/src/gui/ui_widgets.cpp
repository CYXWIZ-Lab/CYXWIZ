#include "ui_widgets.h"

#include "icons.h"
#include "ui_buttons.h"
#include "ui_fonts.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace cyxwiz::ui {

namespace {

constexpr float kTooltipWrap = 420.0f;

// The dialogs open over the window that asks (its OS window when it has one
// of its own); centred on the main window, a dialog asked from a panel in a
// window of its own opened behind that window while blocking it.
ImVec2 WorkSize() {
    const ImGuiViewport* viewport = ImGui::GetWindowViewport();
    return viewport ? viewport->WorkSize : ImVec2(1280.0f, 800.0f);
}

ImVec2 WorkCenter() {
    const ImGuiViewport* viewport = ImGui::GetWindowViewport();
    return viewport ? viewport->GetWorkCenter() : ImVec2(640.0f, 400.0f);
}

}  // namespace

// ---------------------------------------------------------------------------
// Headers and cards

void SectionHeader(const char* title, const char* subtitle) {
    const Tokens& t = CurrentTokens();
    ImGui::Spacing();
    {
        FontScope medium(Font::Medium);
        ImGui::TextColored(t.text_bright, "%s", title);
    }
    if (subtitle && subtitle[0]) {
        ImGui::SameLine(0.0f, t.space_lg);
        ImGui::TextColored(t.text_dim, "%s", subtitle);
    }
    ImGui::Spacing();
}

void BeginCard(const char* id, bool raised, float width) {
    const Tokens& t = CurrentTokens();
    ImGui::PushID(id);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, t.rounding_card);
    // A card is a tinted area, not an outline (owner rule 2026-10-01).
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, t.card_padding);
    // Raised: halfway from the panel to the button tone (both the theme's).
    const ImVec4 fill = raised ? Mix(t.bg_panel, t.bg_raised, 0.5f) : t.bg_panel;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, fill);
    ImGui::PushStyleColor(ImGuiCol_Border, t.border);
    // A card grows with its content and never scrolls: while it grows (a
    // fold opened, rows added) it neither flashes a scrollbar nor takes the
    // wheel from the window it sits in.
    ImGui::BeginChild("##card", ImVec2(std::max(0.0f, width), 0.0f),
                      ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
}

void EndCard() {
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(3);
    ImGui::PopID();
    ImGui::Spacing();
}

void CardHeader(const char* title, const char* subtitle, const StatusStyle* status) {
    const Tokens& t = CurrentTokens();
    {
        FontScope medium(Font::Medium);
        ImGui::TextColored(t.text_bright, "%s", title);
    }
    if (subtitle && subtitle[0]) {
        ImGui::SameLine(0.0f, t.space_md);
        ImGui::TextColored(t.text_dim, "%s", subtitle);
    }
    if (status) {
        const std::string text = std::string(status->icon) + " " + status->label;
        const float width = ImGui::CalcTextSize(text.c_str()).x;
        const float x = ImGui::GetWindowContentRegionMax().x - width;
        if (x > ImGui::GetCursorPosX()) {
            ImGui::SameLine(x);
            ImGui::TextColored(status->colour, "%s", text.c_str());
        } else {
            ImGui::TextColored(status->colour, "%s", text.c_str());
        }
    }
    ImGui::Separator();
    ImGui::Spacing();
}

void CardTitle(const char* title, const char* subtitle) {
    const Tokens& t = CurrentTokens();
    ImGui::TextColored(t.text, "%s", title);
    if (subtitle && subtitle[0]) {
        ImGui::SameLine(0.0f, t.space_md);
        ImGui::TextColored(t.text_dim, "%s", subtitle);
    }
}

void ProgressLine(float fraction, const ImVec4& colour, float width, float height) {
    const Tokens& t = CurrentTokens();
    fraction = std::clamp(fraction, 0.0f, 1.0f);
    if (width <= 0.0f) width = ImGui::GetContentRegionAvail().x;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float y = pos.y + (line - height) * 0.5f;
    draw->AddRectFilled(ImVec2(pos.x, y), ImVec2(pos.x + width, y + height), ImGui::GetColorU32(t.bg_raised),
                        height * 0.5f);
    if (fraction > 0.0f) {
        draw->AddRectFilled(ImVec2(pos.x, y), ImVec2(pos.x + std::max(height, width * fraction), y + height),
                            ImGui::GetColorU32(colour), height * 0.5f);
    }
    ImGui::Dummy(ImVec2(width, line));
}

void KpiCard(const char* id, const char* label, const ImVec4& dot, const char* value, const char* tooltip,
             const char* line1, const ImVec4& line1_colour, const char* line2, const ImVec4& line2_colour,
             const char* line3, const ImVec4& line3_colour) {
    const Tokens& t = CurrentTokens();
    BeginCard(id);
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(at.x + 4.0f, at.y + line * 0.5f), 4.0f, ImGui::GetColorU32(dot));
    ImGui::Dummy(ImVec2(8.0f, line));
    ImGui::SameLine(0.0f, t.space_sm);
    // Wrapped beside the dot: a loss card's title ("Frames loss · audio ·
    // epoch 30") is cut by a narrow card otherwise.
    TextWrapAnywhere(label, t.text_dim);
    // The value in the bold face at 1.45 times the text size.
    ImFont* font = GetFont(Font::Bold) ? GetFont(Font::Bold) : ImGui::GetFont();
    const float size = ImGui::GetFontSize() * 1.45f;
    const ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, value);
    ImGui::GetWindowDrawList()->AddText(font, size, ImGui::GetCursorScreenPos(), ImGui::GetColorU32(t.text), value);
    ImGui::Dummy(extent);
    if (tooltip && tooltip[0]) Tooltip(tooltip);
    // Wrapped at spaces: ImGui's own wrap also breaks after a full stop,
    // which split "0.09s" in a narrow card.
    if (line1 && line1[0]) TextWrapAnywhere(line1, line1_colour);
    if (line2 && line2[0]) TextWrapAnywhere(line2, line2_colour);
    if (line3 && line3[0]) TextWrapAnywhere(line3, line3_colour);
    EndCard();
}

// ---------------------------------------------------------------------------
// Key/value details

void KeyValueTable(const char* id, const std::vector<KeyValue>& rows, int pairs_per_line, bool copy_on_click) {
    const Tokens& t = CurrentTokens();
    std::vector<const KeyValue*> shown;
    for (const auto& row : rows)
        if (!row.value.empty()) shown.push_back(&row);
    if (shown.empty()) return;

    // A key column is a third of its pair. A key it would cut gives each pair a
    // line of its own, and wraps when that is still too narrow.
    float widest_key = 0.0f;
    for (const auto* row : shown) widest_key = std::max(widest_key, ImGui::CalcTextSize(row->key.c_str()).x);
    const float pair_width = ImGui::GetContentRegionAvail().x / 2.0f;
    const bool cut = widest_key > pair_width / 3.0f - 2.0f * ImGui::GetStyle().CellPadding.x;
    const int pairs = cut ? 1 : std::clamp(pairs_per_line, 1, 2);
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp |
                                  ImGuiTableFlags_PadOuterX | ImGuiTableFlags_NoSavedSettings;
    if (!ImGui::BeginTable(id, pairs * 2, flags)) return;
    for (int p = 0; p < pairs; ++p) {
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.6f);
    }
    for (size_t i = 0; i < shown.size(); ++i) {
        if (i % pairs == 0) ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", shown[i]->key.c_str());
        ImGui::PopTextWrapPos();
        ImGui::TableNextColumn();
        TextWrapAnywhere(shown[i]->value, ImGui::GetStyleColorVec4(ImGuiCol_Text));  // a path or key breaks inside the cell
        if (copy_on_click) {
            if (ImGui::IsItemHovered()) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SetTooltip("Click to copy");
            }
            if (ImGui::IsItemClicked()) ImGui::SetClipboardText(shown[i]->value.c_str());
        }
    }
    ImGui::EndTable();
}

std::string FitInMiddle(const std::string& text, float width) {
    if (ImGui::CalcTextSize(text.c_str()).x <= width) return text;
    // Whole characters only: a byte 10xxxxxx goes on with the character before it.
    const auto inside = [&text](size_t at) { return at < text.size() && (static_cast<unsigned char>(text[at]) & 0xC0) == 0x80; };
    size_t head = text.size() / 2;
    size_t tail = head;
    std::string cut;
    do {
        // The longer side loses its character next to the gap.
        if (head >= text.size() - tail) {
            if (head == 0) break;
            do --head; while (head > 0 && inside(head));
        } else {
            do ++tail; while (inside(tail));
        }
        while (inside(tail)) ++tail;
        while (head > 0 && inside(head)) --head;
        cut = text.substr(0, head) + "\xE2\x80\xA6" + text.substr(tail);
    } while (ImGui::CalcTextSize(cut.c_str()).x > width);
    return cut;
}

void TextWrapAnywhere(const std::string& text, const ImVec4& colour) {
    const float width = std::max(ImGui::GetFontSize(), ImGui::GetContentRegionAvail().x);
    const char* s = text.c_str();
    const char* const end = s + text.size();
    const auto next_char = [end](const char* p) {
        unsigned int c = 0;
        const int n = ImTextCharFromUtf8(&c, p, end);
        return p + std::max(1, n);
    };
    ImFont* font = ImGui::GetFont();
    const float font_size = ImGui::GetFontSize();
    ImGui::BeginGroup();
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    // The lines of one value as close as ImGui's own wrap puts them.
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 0.0f));
    do {
        const char* line_end = static_cast<const char*>(std::memchr(s, '\n', static_cast<size_t>(end - s)));
        if (!line_end) line_end = end;
        // The longest part of the line that fits.
        const char* fit = s;
        float x = 0.0f;
        while (fit < line_end) {
            const char* after = next_char(fit);
            x += font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, fit, after).x;  // unrounded advance
            if (x > width && fit > s) break;
            fit = after;
        }
        const char* cut = fit;
        if (fit < line_end) {
            // Prefer the last space, then the last \ or /, inside what fits.
            const char* at_space = nullptr;
            const char* at_slash = nullptr;
            for (const char* p = s; p < fit; ++p) {
                if (*p == ' ') at_space = p + 1;
            }
            if (*fit == ' ') at_space = fit + 1;  // the line ends at the space that overflows
            for (const char* p = s; p < fit; ++p) {
                if (*p == '\\' || *p == '/') at_slash = p + 1;
            }
            if (at_space && at_space > s) cut = at_space;
            else if (at_slash && at_slash > s) cut = at_slash;
        }
        const char* shown_end = cut;
        while (shown_end > s && shown_end[-1] == ' ' && cut != line_end) --shown_end;
        ImGui::TextUnformatted(s, shown_end);
        s = cut;
        if (s == line_end && s < end) ++s;  // the newline
    } while (s < end);
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
    ImGui::EndGroup();
}

void FactsTable(const char* id, const std::vector<KeyValue>& rows) {
    const Tokens& t = CurrentTokens();
    // The labels' column: a fifth of the width, more when a label needs it (a
    // narrow panel cut "Sequence lengths"), at most two fifths, where it wraps.
    const float available = std::max(0.0f, ImGui::GetContentRegionAvail().x);
    float widest = 0.0f;
    for (const auto& row : rows)
        if (!row.value.empty()) widest = std::max(widest, ImGui::CalcTextSize(row.key.c_str()).x);
    const float key_width = std::clamp(widest, available * 0.22f, available * 0.4f);
    if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings)) return;
    ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, key_width);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    for (const auto& row : rows) {
        if (row.value.empty()) continue;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        TextWrapAnywhere(row.key, t.text_dim);
        ImGui::TableNextColumn();
        TextWrapAnywhere(row.value, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    ImGui::EndTable();
}

// ---------------------------------------------------------------------------
// Status vocabulary

void StatusText(Status status, const char* text) {
    const StatusStyle s = StatusStyleFor(status);
    ImGui::TextColored(s.colour, "%s %s", s.icon, text && text[0] ? text : s.label);
}

void Chip(const char* text, const ImVec4& colour) {
    const Tokens& t = CurrentTokens();
    const float line_height = ImGui::GetFrameHeight() - 4.0f;
    const float dot = 6.0f;
    const float inset = t.space_md * 2.0f + dot + t.space_sm;
    ImVec2 text_size = ImGui::CalcTextSize(text);
    float avail = ImGui::GetContentRegionAvail().x;
    // After SameLine with too little room left: the next line, when a whole
    // line holds it (a pill wrapped beside a name broke its word).
    const ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (window->DC.IsSameLine && inset + text_size.x > avail) {
        const float line_start = window->Pos.x + window->DC.Indent.x + window->DC.ColumnsOffset.x;
        if (inset + text_size.x <= avail + (window->DC.CursorPos.x - line_start)) {
            ImGui::NewLine();
            avail = ImGui::GetContentRegionAvail().x;
        }
    }
    // Wider than the room left: the text wraps inside a taller pill (a narrow
    // panel cut the chip off at its edge).
    float wrap = 0.0f;
    if (inset + text_size.x > avail && avail > inset + ImGui::GetFontSize() * 2.0f) {
        wrap = avail - inset;
        text_size = ImGui::CalcTextSize(text, nullptr, false, wrap);
    }
    const float height = std::max(line_height, text_size.y + (line_height - ImGui::GetTextLineHeight()));
    const ImVec2 size(inset + text_size.x, height);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    ImGui::Dummy(size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), ToU32(WithAlpha(colour, 0.16f)), line_height * 0.5f);
    const float top = pos.y + (height - text_size.y) * 0.5f;
    dl->AddCircleFilled(ImVec2(pos.x + t.space_md + dot * 0.5f, top + ImGui::GetTextLineHeight() * 0.5f), dot * 0.5f,
                        ToU32(colour));
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(pos.x + t.space_md + dot + t.space_sm, top),
                ToU32(colour), text, nullptr, wrap);
}

float ChipWidth(const char* text) {
    const Tokens& t = CurrentTokens();
    return t.space_md * 2.0f + 6.0f + t.space_sm + ImGui::CalcTextSize(text).x;
}

void StatusChip(Status status, const char* text) {
    const StatusStyle s = StatusStyleFor(status);
    Chip(text && text[0] ? text : s.label, s.colour);
}

void StatusLegend(std::initializer_list<Status> statuses) {
    const Tokens& t = CurrentTokens();
    ImGui::TextColored(t.text_dim, "Status:");
    for (Status status : statuses) {
        const StatusStyle s = StatusStyleFor(status);
        ImGui::SameLine(0.0f, t.space_lg);
        ImGui::TextColored(s.colour, "%s", s.icon);
        ImGui::SameLine(0.0f, t.space_xs);
        ImGui::TextColored(t.text_dim, "%s", s.label);
    }
}

// ---------------------------------------------------------------------------
// Tooltips

void Tooltip(const char* text) {
    if (!text || !text[0]) return;
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayNormal)) return;
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(kTooltipWrap);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

bool SameLineRight(float width, float gap) {
    // Window-local x where the last item ended (GetCursorPosX would already
    // be at the start of the next line).
    const float last_end = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetScrollX();
    const float x = ImGui::GetContentRegionMax().x - width;
    if (x < last_end + gap) return false;
    ImGui::SameLine(x);
    return true;
}

void HelpMarker(const char* text) {
    const Tokens& t = CurrentTokens();
    ImGui::TextColored(t.text_dim, "(?)");
    Tooltip(text);
}

// ---------------------------------------------------------------------------
// Search field

bool SearchField(const char* id, char* buffer, size_t size, const char* hint, float width,
                 ImGuiInputTextFlags flags) {
    const Tokens& t = CurrentTokens();
    const std::string hint_text = std::string(ICON_FA_MAGNIFYING_GLASS) + "  " + (hint ? hint : "Search");
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, t.rounding_field);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, t.bg_input);
    ImGui::SetNextItemWidth(width > 0.0f ? width : -FLT_MIN);
    const bool changed = ImGui::InputTextWithHint(id, hint_text.c_str(), buffer, size, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    return changed;
}

// ---------------------------------------------------------------------------
// Flow row

FlowRow::FlowRow(float right_edge)
    : right(right_edge > 0.0f ? right_edge : ImGui::GetWindowContentRegionMax().x + ImGui::GetScrollX()) {}

bool FlowRow::Next(float item_width) {
    if (first) {
        first = false;
        return false;
    }
    // Content coordinates, as GetCursorPosX (a window scrolled sideways)
    const float x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetScrollX() +
                    ImGui::GetStyle().ItemSpacing.x;
    if (x + item_width <= right) {
        ImGui::SameLine();
        return false;
    }
    return true;  // the caller draws on the new line ImGui already started
}

// ---------------------------------------------------------------------------
// Settings column + results area

namespace {
constexpr float kHandleWidth = 7.0f;
constexpr float kMinColumnWidth = 200.0f;
}  // namespace

void BeginSettingsColumn(const char* id, float default_width) {
    const Tokens& t = CurrentTokens();
    ImGui::PushID(id);
    float* width = ImGui::GetStateStorage()->GetFloatRef(ImGui::GetID("##column_width"), default_width);
    const float avail = ImGui::GetContentRegionAvail().x;
    *width = std::clamp(*width, kMinColumnWidth, std::max(kMinColumnWidth, avail * 0.6f));

    // Areas are told apart by tone, not outlines (owner rule 2026-10-01): the
    // column sits one step above the window, so the input-toned fields read on it.
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, Mix(t.bg_window, t.bg_raised, 0.4f));
    ImGui::BeginChild("##settings", ImVec2(*width, 0.0f), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
}

void BeginResultsArea() {
    const Tokens& t = CurrentTokens();
    ImGui::EndChild();

    // Drag handle between the panes: a short grip in the surface tone.
    float* width = ImGui::GetStateStorage()->GetFloatRef(ImGui::GetID("##column_width"));
    ImGui::SameLine(0.0f, 0.0f);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float height = std::max(ImGui::GetContentRegionAvail().y, 1.0f);
    ImGui::InvisibleButton("##handle", ImVec2(kHandleWidth, height));
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    if (hovered || active) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    if (active) *width += ImGui::GetIO().MouseDelta.x;
    const float grip = 28.0f;
    const ImVec2 grip_min(pos.x + kHandleWidth * 0.5f - 1.0f, pos.y + (height - grip) * 0.5f);
    ImGui::GetWindowDrawList()->AddRectFilled(grip_min, ImVec2(grip_min.x + 2.0f, grip_min.y + grip),
                                              ToU32(hovered || active ? t.border : t.border_soft), 1.0f);

    ImGui::SameLine(0.0f, 0.0f);
    ImGui::BeginChild("##results", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AlwaysUseWindowPadding);
}

void EndResultsArea() {
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopID();
}

void SettingsSection(const char* title) {
    const Tokens& t = CurrentTokens();
    std::string upper(title);
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (ImGui::GetCursorPosY() > ImGui::GetStyle().WindowPadding.y + 1.0f) ImGui::Spacing();
    FontScope font(Font::Medium);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
    ImGui::TextUnformatted(upper.c_str());
    ImGui::PopStyleColor();
}

void FieldLabel(const char* label) {
    const Tokens& t = CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
    // In a table the next cell inherits the frame baseline of the widget in the
    // cell before it, which drew this label a frame padding lower; start at the top.
    ImGui::GetCurrentWindow()->DC.CurrLineTextBaseOffset = 0.0f;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(label);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    ImGui::SetNextItemWidth(-FLT_MIN);
}

void BeginInsetList(const char* id, float height) {
    const Tokens& t = CurrentTokens();
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, t.rounding_field);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_input);
    // Checkbox frames on the raised tone, so an unchecked box shows on the list.
    ImGui::PushStyleColor(ImGuiCol_FrameBg, t.bg_raised);
    const ImGuiChildFlags flags =
        ImGuiChildFlags_AlwaysUseWindowPadding | (height > 0.0f ? ImGuiChildFlags_None : ImGuiChildFlags_AutoResizeY);
    ImGui::BeginChild(id, ImVec2(0.0f, height), flags);
}

void EndInsetList() {
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(2);
}

// ---------------------------------------------------------------------------
// Empty state

void NoticeLine(const std::string& text, const ImVec4& tone) {
    const Tokens& t = CurrentTokens();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x;
    const float wrap = std::max(40.0f, w - 36.0f);
    const float h = ImGui::CalcTextSize(text.c_str(), nullptr, false, wrap).y + 10.0f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), ToU32(Mix(t.bg_window, tone, 0.10f)), 4.0f);
    dl->AddCircleFilled(ImVec2(p.x + 14.0f, p.y + 5.0f + ImGui::GetTextLineHeight() * 0.5f), 3.5f, ToU32(tone));
    ImGui::SetCursorScreenPos(ImVec2(p.x + 26.0f, p.y + 5.0f));
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
    ImGui::TextColored(t.text, "%s", text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h + 4.0f));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
}

bool NumberField(const char* id, double* value, const NumberFieldOptions& o) {
    // Drafts by widget id while a field is being typed in.
    static std::unordered_map<ImGuiID, double> drafts;
    const ImGuiID key = ImGui::GetID(id);
    const auto clamp = [&](double v) { return std::isfinite(v) ? std::clamp(v, o.min, o.max) : *value; };
    bool changed = false;
    ImGui::PushID(id);
    auto it = drafts.find(key);
    const double now = std::isnan(*value) ? 0.0 : *value;
    const bool empty = it == drafts.end() && std::isnan(*value);
    // An empty field holds -0: drawn as nothing, and a 0 typed into it differs.
    double shown = empty ? -0.0 : it != drafts.end() ? it->second : now;
    ImGui::SetNextItemWidth(o.width);
    if (ImGui::InputDouble("##number", &shown, 0.0, 0.0, o.format, empty ? ImGuiInputTextFlags_DisplayEmptyRefVal : 0))
        drafts[key] = shown;
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        if (auto d = drafts.find(key); d != drafts.end()) {
            const double v = clamp(d->second);
            drafts.erase(d);
            if (v != *value) {
                *value = v;
                changed = true;
            }
        }
    } else if (!ImGui::IsItemActive()) {
        drafts.erase(key);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        char range[96] = "";
        const bool low = o.min > -1e299, high = o.max < 1e299;
        char lo[32], hi[32];
        std::snprintf(lo, sizeof(lo), o.format, o.min);
        std::snprintf(hi, sizeof(hi), o.format, o.max);
        if (low && high) std::snprintf(range, sizeof(range), "%s to %s", lo, hi);
        else if (low) std::snprintf(range, sizeof(range), "at least %s", lo);
        else if (high) std::snprintf(range, sizeof(range), "at most %s", hi);
        if (o.hint && *range) ImGui::SetTooltip("%s (%s)", o.hint, range);
        else if (o.hint) ImGui::SetTooltip("%s", o.hint);
        else if (*range) ImGui::SetTooltip("%s", range);
    }
    if (o.step > 0.0) {
        for (const auto& [label, sign] : {std::pair<const char*, double>{"-", -1.0}, {"+", 1.0}}) {
            ImGui::SameLine(0.0f, 4.0f);
            if (SecondaryButton(label)) {
                // Whole steps from the value, so 1.5 + 0.1 is 1.6, not 1.6000000000000001.
                const double v = clamp(std::round((now + sign * o.step) / o.step) * o.step);
                if (v != *value) {
                    *value = v;
                    changed = true;
                }
            }
        }
    }
    ImGui::PopID();
    return changed;
}

bool TextField(const char* id, std::string* value, float width, const char* hint) {
    // Drafts by widget id while a field is being typed in.
    static std::unordered_map<ImGuiID, std::string> drafts;
    const ImGuiID key = ImGui::GetID(id);
    bool changed = false;
    ImGui::PushID(id);
    const auto it = drafts.find(key);
    char shown[512] = {};
    std::strncpy(shown, (it != drafts.end() ? it->second : *value).c_str(), sizeof(shown) - 1);
    ImGui::SetNextItemWidth(width > 0.0f ? width : -FLT_MIN);
    if (ImGui::InputText("##text", shown, sizeof(shown))) drafts[key] = shown;
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        if (const auto draft = drafts.find(key); draft != drafts.end()) {
            if (draft->second != *value) {
                *value = draft->second;
                changed = true;
            }
            drafts.erase(draft);
        }
    } else if (!ImGui::IsItemActive()) {
        drafts.erase(key);
    }
    if (hint && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) ImGui::SetTooltip("%s", hint);
    ImGui::PopID();
    return changed;
}

bool NumberField(const char* id, float* value, const NumberFieldOptions& options) {
    double v = *value;
    if (!NumberField(id, &v, options)) return false;
    *value = static_cast<float>(v);
    return true;
}

bool NumberField(const char* id, int* value, int min, int max, int step, float width, const char* hint) {
    NumberFieldOptions o;
    o.min = min;
    o.max = max;
    o.step = step;
    o.format = "%.0f";
    o.width = width;
    o.hint = hint;
    double v = *value;
    if (!NumberField(id, &v, o)) return false;
    *value = static_cast<int>(std::lround(v));
    return true;
}

bool ColourField(const char* id, ImVec4* colour, bool with_alpha) {
    ImGui::PushID(id);
    bool changed = false;
    const float h = ImGui::GetFrameHeight();
    if (ImGui::ColorButton("##swatch", *colour, ImGuiColorEditFlags_AlphaPreviewHalf, ImVec2(h, h)))
        ImGui::OpenPopup("##picker");
    if (ImGui::BeginPopup("##picker")) {
        const ImGuiColorEditFlags flags = ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoSidePreview |
                                          (with_alpha ? ImGuiColorEditFlags_AlphaBar : ImGuiColorEditFlags_NoAlpha);
        changed |= ImGui::ColorPicker4("##picker_body", &colour->x, flags);
        ImGui::EndPopup();
    }
    const auto to_byte = [](float v) { return static_cast<int>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    int rgba[4] = {to_byte(colour->x), to_byte(colour->y), to_byte(colour->z), to_byte(colour->w)};
    ImGui::SameLine();
    char hex[16];
    if (with_alpha)
        std::snprintf(hex, sizeof(hex), "#%02X%02X%02X%02X", rgba[0], rgba[1], rgba[2], rgba[3]);
    else
        std::snprintf(hex, sizeof(hex), "#%02X%02X%02X", rgba[0], rgba[1], rgba[2]);
    ImGui::SetNextItemWidth(ImGui::CalcTextSize("#WWWWWWWW").x + ImGui::GetStyle().FramePadding.x * 2.0f);
    ImGui::InputText("##hex", hex, sizeof(hex), ImGuiInputTextFlags_CharsUppercase | ImGuiInputTextFlags_AutoSelectAll);
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        const char* digits = hex[0] == '#' ? hex + 1 : hex;
        const size_t n = std::strlen(digits);
        // Every character a hex digit ("12ZZZZ" read as #000012 before).
        const bool all_hex = std::all_of(digits, digits + n, [](char ch) { return std::isxdigit(static_cast<unsigned char>(ch)) != 0; });
        if ((n == 6 || (with_alpha && n == 8)) && all_hex) {
            unsigned int value = static_cast<unsigned int>(std::strtoul(digits, nullptr, 16));
            if (n == 6) value = (value << 8) | static_cast<unsigned int>(rgba[3]);
            *colour = ImVec4(static_cast<float>((value >> 24) & 0xFF) / 255.0f, static_cast<float>((value >> 16) & 0xFF) / 255.0f,
                             static_cast<float>((value >> 8) & 0xFF) / 255.0f, static_cast<float>(value & 0xFF) / 255.0f);
            changed = true;
        }
    }
    const char* names[4] = {"##r", "##g", "##b", "##a"};
    const char* hints[4] = {"Red", "Green", "Blue", "Alpha (opacity)"};
    for (int i = 0; i < (with_alpha ? 4 : 3); ++i) {
        ImGui::SameLine();
        if (NumberField(names[i], &rgba[i], 0, 255, 1, 38.0f, hints[i])) {
            (&colour->x)[i] = static_cast<float>(rgba[i]) / 255.0f;
            changed = true;
        }
    }
    ImGui::PopID();
    return changed;
}

void EmptyState(const char* icon, const char* title, const char* hint) {
    const Tokens& t = CurrentTokens();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float block = (icon && icon[0] ? ImGui::GetTextLineHeight() * 2.0f : 0.0f) +
                        ImGui::GetTextLineHeightWithSpacing() * (hint && hint[0] ? 2.0f : 1.0f);
    const float top = std::max(0.0f, (avail.y - block) * 0.4f);
    ImGui::Dummy(ImVec2(0.0f, top));
    auto centred = [&](const char* text, const ImVec4& colour, float scale) {
        ImGui::SetWindowFontScale(scale);
        const float width = ImGui::CalcTextSize(text).x;
        ImGui::SetCursorPosX(std::max(0.0f, (ImGui::GetWindowContentRegionMax().x - width) * 0.5f));
        ImGui::TextColored(colour, "%s", text);
        ImGui::SetWindowFontScale(1.0f);
    };
    // The title and the hint wrap into centred lines that fit the area (a
    // single line ran past both edges of a narrow panel).
    const float max_width = std::min(std::max(avail.x - ImGui::GetStyle().ItemSpacing.x * 2.0f, 80.0f), 420.0f);
    auto wrapped = [&](const char* text, const ImVec4& colour) {
        std::string line;
        std::string word;
        const auto flush = [&]() {
            if (!line.empty()) centred(line.c_str(), colour, 1.0f);
            line.clear();
        };
        for (const char* c = text;; ++c) {
            if (*c == ' ' || *c == '\0') {
                const std::string candidate = line.empty() ? word : line + " " + word;
                if (!line.empty() && ImGui::CalcTextSize(candidate.c_str()).x > max_width) {
                    flush();
                    line = word;
                } else {
                    line = candidate;
                }
                word.clear();
                if (*c == '\0') break;
            } else {
                word += *c;
            }
        }
        flush();
    };
    if (icon && icon[0]) centred(icon, t.text_faint, 2.0f);
    wrapped(title, t.text_dim);
    if (hint && hint[0]) wrapped(hint, t.text_faint);
}

// ---------------------------------------------------------------------------
// Dialogs

namespace {
float FooterHeight() {
    const ImGuiStyle& style = ImGui::GetStyle();
    return ImGui::GetFrameHeight() + CurrentTokens().button_padding.y + style.ItemSpacing.y * 3.0f + 1.0f;
}
}  // namespace

bool BeginDialog(const char* title, const DialogOptions& options) {
    const Tokens& t = CurrentTokens();
    const ImVec2 work = WorkSize();
    const ImVec2 size(std::min(options.size.x, work.x * 0.92f), std::min(options.size.y, work.y * 0.92f));
    ImGui::SetNextWindowPos(WorkCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(size, ImGuiCond_Appearing);
    ImGui::SetNextWindowSizeConstraints(options.min_size, ImVec2(work.x * 0.95f, work.y * 0.95f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const ImGuiWindowFlags flags = options.resizable ? ImGuiWindowFlags_None : ImGuiWindowFlags_NoResize;
    const bool open = ImGui::BeginPopupModal(title, options.open, flags);
    ImGui::PopStyleVar(2);
    if (!open) return false;
    ImGui::BeginChild("##dialog_body", ImVec2(0.0f, -FooterHeight()), ImGuiChildFlags_None);
    return true;
}

DialogResult EndDialog(const char* primary_label, const char* secondary_label, bool primary_enabled,
                       const char* primary_disabled_reason, bool danger, bool close_on_primary) {
    const Tokens& t = CurrentTokens();
    ImGui::EndChild();
    ImGui::Separator();
    ImGui::Spacing();
    DialogResult result = DialogResult::None;
    const float primary_w = ButtonWidth(primary_label, ButtonSize::Regular);
    const float secondary_w = secondary_label && secondary_label[0] ? ButtonWidth(secondary_label, ButtonSize::Regular) : 0.0f;
    const float total = primary_w + (secondary_w > 0.0f ? secondary_w + t.space_md : 0.0f);
    const float x = ImGui::GetWindowContentRegionMax().x - total;
    if (x > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(x);
    const bool primary = danger ? DangerButton(primary_label, primary_enabled, primary_disabled_reason, ButtonSize::Regular)
                                : PrimaryButton(primary_label, primary_enabled, primary_disabled_reason);
    if (primary) result = DialogResult::Primary;
    if (secondary_w > 0.0f) {
        ImGui::SameLine(0.0f, t.space_md);
        if (SecondaryButton(secondary_label, true, nullptr, ButtonSize::Regular)) result = DialogResult::Secondary;
    }
    if (result == DialogResult::None && ImGui::IsKeyPressed(ImGuiKey_Escape)) result = DialogResult::Secondary;
    if (result == DialogResult::Secondary || (result == DialogResult::Primary && close_on_primary)) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
    return result;
}

DialogResult ConfirmDialog(const char* title, const char* message, const char* confirm_label, bool danger,
                           const std::vector<std::string>& bullets) {
    const Tokens& t = CurrentTokens();
    ImGui::SetNextWindowPos(WorkCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(460.0f, 0.0f), ImVec2(640.0f, WorkSize().y * 0.9f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const bool open = ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar(2);
    if (!open) return DialogResult::None;

    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 600.0f);
    ImGui::TextUnformatted(message);
    ImGui::PopTextWrapPos();
    if (!bullets.empty()) {
        ImGui::Spacing();
        for (const auto& b : bullets) ImGui::BulletText("%s", b.c_str());
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    DialogResult result = DialogResult::None;
    const float total = ButtonWidth(confirm_label, ButtonSize::Regular) + t.space_md + ButtonWidth("Cancel", ButtonSize::Regular);
    const float x = ImGui::GetWindowContentRegionMax().x - total;
    if (x > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(x);
    const bool confirmed = danger ? DangerButton(confirm_label, true, nullptr, ButtonSize::Regular)
                                  : PrimaryButton(confirm_label);
    if (confirmed) result = DialogResult::Primary;
    ImGui::SameLine(0.0f, t.space_md);
    if (SecondaryButton("Cancel", true, nullptr, ButtonSize::Regular)) result = DialogResult::Secondary;
    if (result == DialogResult::None && ImGui::IsKeyPressed(ImGuiKey_Escape)) result = DialogResult::Secondary;
    if (result != DialogResult::None) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return result;
}

DialogResult ChoiceDialog(const char* title, const char* message, const char* primary_label,
                          const char* danger_label, const char* secondary_label, const std::string& error) {
    const Tokens& t = CurrentTokens();
    ImGui::SetNextWindowPos(WorkCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(480.0f, 0.0f), ImVec2(640.0f, WorkSize().y * 0.9f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const bool open = ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar(2);
    if (!open) return DialogResult::None;

    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 600.0f);
    ImGui::TextUnformatted(message);
    if (!error.empty()) {
        ImGui::Spacing();
        StatusText(Status::Failed, error.c_str());
    }
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    DialogResult result = DialogResult::None;
    if (PrimaryButton(primary_label)) result = DialogResult::Primary;
    ImGui::SameLine(0.0f, t.space_md);
    if (DangerButton(danger_label, true, nullptr, ButtonSize::Regular)) result = DialogResult::Danger;
    // The way back at the right edge, never over the two answers.
    const float after_answers = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + t.space_md;
    const float back_w = ButtonWidth(secondary_label, ButtonSize::Regular);
    ImGui::SameLine(std::max(after_answers, ImGui::GetWindowContentRegionMax().x - back_w));
    if (SecondaryButton(secondary_label, true, nullptr, ButtonSize::Regular)) result = DialogResult::Secondary;
    if (result == DialogResult::None && ImGui::IsKeyPressed(ImGuiKey_Escape)) result = DialogResult::Secondary;
    if (result != DialogResult::None) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return result;
}

bool MessageDialog(const char* title, const char* message) {
    const Tokens& t = CurrentTokens();
    ImGui::SetNextWindowPos(WorkCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(420.0f, 0.0f), ImVec2(640.0f, WorkSize().y * 0.9f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, t.rounding_card);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const bool open = ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar(2);
    if (!open) return false;
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 600.0f);
    ImGui::TextUnformatted(message);
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    const float x = ImGui::GetWindowContentRegionMax().x - ButtonWidth("OK", ButtonSize::Regular);
    if (x > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(x);
    bool dismissed = PrimaryButton("OK") || ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsKeyPressed(ImGuiKey_Enter);
    if (dismissed) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return dismissed;
}

void SheetTiles(const std::vector<SheetTile>& tiles, float width, float aspect, size_t per_row) {
    const Tokens& t = CurrentTokens();
    const float gap = 10.0f;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const ImVec2 size(width, std::max(1.0f, width * aspect));
    size_t in_row = 0;
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (i > 0) {
            const bool row_full = per_row > 0 && in_row >= per_row;
            ImGui::SameLine(0.0f, gap);
            if (row_full || (per_row == 0 && ImGui::GetCursorScreenPos().x + width > right)) {
                ImGui::NewLine();
                in_row = 0;
            }
        }
        ++in_row;
        ImGui::PushID(static_cast<int>(i));
        ImGui::BeginGroup();
        if (tiles[i].texture) ImGui::Image(tiles[i].texture, size);
        else ImGui::Dummy(size);
        if (!tiles[i].name.empty()) {
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
            ImGui::TextColored(t.text_dim, "%s", tiles[i].name.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndGroup();
        ImGui::PopID();
    }
}

void SheetCountMark(ImDrawList* draw_list, const ImVec2& p1, size_t more) {
    if (!draw_list || more == 0) return;
    const Tokens& t = CurrentTokens();
    const std::string text = "+" + std::to_string(more);
    const ImVec2 size = ImGui::CalcTextSize(text.c_str());
    const ImVec2 pad(5.0f, 1.0f);
    const ImVec2 b1(p1.x - 3.0f, p1.y - 3.0f);
    const ImVec2 b0(b1.x - size.x - 2.0f * pad.x, b1.y - size.y - 2.0f * pad.y);
    draw_list->AddRectFilled(b0, b1, ToU32(t.bg_input), 4.0f);
    draw_list->AddText(ImVec2(b0.x + pad.x, b0.y + pad.y), ToU32(t.text), text.c_str());
}

void SheetTooltip(const std::vector<SheetTile>& tiles, float aspect) {
    if (tiles.empty() || !ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) return;
    ImGui::BeginTooltip();
    SheetTiles(tiles, 112.0f, aspect, 4);
    ImGui::EndTooltip();
}

}  // namespace cyxwiz::ui
