#include "properties_rows.h"

#include "icons.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_fonts.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <string>

namespace gui::properties_rows {

namespace {

using cyxwiz::properties_view::ChipKind;
using cyxwiz::properties_view::Truth;

struct Frame {
    const cyxwiz::properties_view::View* view = nullptr;
    std::set<std::string>* shown = nullptr;
    bool details = false;
    bool narrow = false;  // the panel is too narrow for chips beside a value
};
Frame g_frame;

// Below this the rows give the value the room: a smaller label share and the
// status as a coloured mark (its text on hover) instead of a chip. A chip and
// an 84 px label left a name one letter per line in a 200 px panel.
constexpr float kNarrowPanel = 320.0f;

// The label column: a share of the panel, never narrower than a short label.
float LabelWidth() {
    const float avail = ImGui::GetContentRegionAvail().x;
    if (g_frame.narrow) return cyxwiz::ui::CurrentTokens().space_xs;
    return std::clamp(avail * 0.38f, 84.0f, 220.0f);
}

// The status column fits the widest chip this view will show (a mark when narrow).
float StatusWidth() {
    float width = ImGui::CalcTextSize(ICON_FA_CIRCLE_CHECK).x;
    if (!g_frame.view || g_frame.narrow) return width;
    for (const auto& truth : g_frame.view->truths) {
        if (!truth.chips.empty() && truth.chips.front().kind != ChipKind::Ok)
            width = std::max(width, cyxwiz::ui::ChipWidth(truth.chips.front().text.c_str()));
    }
    return width;
}

void TruthTooltip(const Truth& truth) {
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
    for (const auto& chip : truth.chips) {
        ImGui::TextColored(ChipColour(chip.kind), "%s", chip.text.c_str());
        ImGui::SameLine();
    }
    ImGui::NewLine();
    ImGui::TextColored(t.text_dim, "%s", truth.provenance.c_str());
    for (const auto& [key, value] : truth.aliases) ImGui::TextColored(t.text_dim, "Alias %s = %s", key.c_str(), value.c_str());
    if (!truth.message.empty()) ImGui::TextUnformatted(truth.message.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

// A path or a name breaks after its separators, not letter by letter
// (ImGui wraps at spaces only, so a long name in a narrow column split
// mid-word). A part wider than the column still wraps.
void BreakableText(const std::string& path, const ImVec4& colour) {
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    size_t start = 0;
    while (start < path.size()) {
        const size_t separator = path.find_first_of("/\\_-.", start);
        const size_t end = separator == std::string::npos ? path.size() : separator + 1;
        const std::string part = path.substr(start, end - start);
        if (start > 0) {
            ImGui::SameLine(0.0f, 0.0f);
            if (ImGui::GetCursorScreenPos().x + ImGui::CalcTextSize(part.c_str()).x > right) ImGui::NewLine();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(colour, "%s", part.c_str());
        ImGui::PopTextWrapPos();
        start = end;
    }
}

// One run of characters a line break can only split mid-word: a path or a
// name such as sft_train_windows.parquet.
bool Breakable(const std::string& value) {
    return value.size() > 1 && value.find_first_of("/\\_-.") != std::string::npos &&
           value.find_first_of(" \n") == std::string::npos;
}

// A number grouped by commas ("8,000"): ImGui's wrapping may break a line
// after any comma, which would split it into "8," and "000"
bool HasGroupedNumber(const std::string& text) {
    for (size_t i = 1; i + 1 < text.size(); ++i)
        if (text[i] == ',' && std::isdigit(static_cast<unsigned char>(text[i - 1])) &&
            std::isdigit(static_cast<unsigned char>(text[i + 1])))
            return true;
    return false;
}

// Text wrapped at its spaces only, so a grouped number stays on one line: the
// breaks become newlines in one text item, spaced as ImGui's own wrapping (a
// single word wider than the cell still wraps as ImGui wraps it)
void SpaceWrappedText(const std::string& text, const ImVec4& colour) {
    const float width = ImGui::GetContentRegionAvail().x;
    std::string wrapped, line;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find(' ', start);
        if (end == std::string::npos) end = text.size();
        const std::string word = text.substr(start, end - start);
        const std::string longer = line.empty() ? word : line + " " + word;
        if (!line.empty() && ImGui::CalcTextSize(longer.c_str()).x > width) {
            wrapped += line + "\n";
            line = word;
        } else {
            line = longer;
        }
        start = end + 1;
    }
    wrapped += line;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", wrapped.c_str());
    ImGui::PopTextWrapPos();
}

void DetailsRow(const Truth& truth) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    // Spans the editor and status columns.
    ImGui::TableSetColumnIndex(1);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", truth.provenance.c_str());
    for (const auto& [key, value] : truth.aliases) ImGui::TextColored(t.text_dim, "Alias %s = %s", key.c_str(), value.c_str());
    if (!truth.message.empty()) ImGui::TextColored(t.text_dim, "%s", truth.message.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace

void BeginFrame(const cyxwiz::properties_view::View* view, std::set<std::string>* shown_keys, bool show_details) {
    g_frame.view = view;
    g_frame.shown = shown_keys;
    g_frame.details = show_details;
}

Rows::Rows(const char* id) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const float available = ImGui::GetContentRegionAvail().x;
    // Scale the compact layout with the active UI font as well as the dock.
    g_frame.narrow = available < std::max(kNarrowPanel, 20.0f * ImGui::GetFontSize());
    const float label_width = LabelWidth();
    const float status_width = StatusWidth();
    // A narrow label share splits ordinary words in the middle. Give all
    // editors in this group the same left edge and the full remaining width.
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(t.space_sm, t.space_xs));
    ok = ImGui::BeginTable(id, 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoPadOuterX);
    if (ok) {
        // Keep the three column indices used by custom editors. When labels
        // share the editor column, the first column becomes a small indent.
        ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, label_width);
        ImGui::TableSetupColumn("##editor", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("##status", ImGuiTableColumnFlags_WidthFixed, status_width);
    }
}

Rows::~Rows() {
    if (ok) ImGui::EndTable();
    ImGui::PopStyleVar();
}

namespace {

// The label cell: the text (wrapped at the cell), " *" when required, and
// `tooltip` on hover. Leaves the cursor in the label cell.
void LabelCell(const char* label, bool required, const char* tooltip) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(g_frame.narrow ? 1 : 0);
    if (!g_frame.narrow) ImGui::AlignTextToFramePadding();
    const float marker = required ? 2.0f + ImGui::CalcTextSize("*").x : 0.0f;
    const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x - marker);
    ImGui::BeginGroup();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextUnformatted(label);
    ImGui::PopTextWrapPos();
    if (required) {
        ImGui::SameLine(0.0f, 2.0f);
        ImGui::TextColored(t.warning, "*");
    }
    ImGui::EndGroup();
    if (tooltip && tooltip[0]) cyxwiz::ui::Tooltip(tooltip);
}

void EditorCell() {
    if (!g_frame.narrow) ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-FLT_MIN);
}

}  // namespace

void Label(const char* label, bool required, const char* tooltip) {
    LabelCell(label, required, tooltip);
    EditorCell();
}

bool LabelWithReset(const char* label, bool required, const char* tooltip, const char* reset_tooltip, bool* drawn) {
    LabelCell(label, required, tooltip);
    // LinkButton pads 2 px on each side.
    const char* reset_label = ICON_FA_ROTATE_LEFT "##reset";
    const float gap = cyxwiz::ui::CurrentTokens().space_sm;
    const float width = ImGui::CalcTextSize(reset_label, nullptr, true).x + 4.0f;
    const float cell_end = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const bool fits = ImGui::GetItemRectMax().x + gap + width <= cell_end;
    bool clicked = false;
    if (fits) {
        ImGui::SameLine(0.0f, gap);
        clicked = cyxwiz::ui::LinkButton(reset_label);
        if (reset_tooltip && reset_tooltip[0]) cyxwiz::ui::Tooltip(reset_tooltip);
    }
    if (drawn) *drawn = fits;
    EditorCell();
    return clicked;
}

void Note(const char* text) { Note(text, cyxwiz::ui::CurrentTokens().text_dim); }

void Note(const char* text, const ImVec4& colour) {
    if (!text || !text[0]) return;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(1);
    const std::string note(text);
    if (HasGroupedNumber(note) && note.find('\n') == std::string::npos) {
        SpaceWrappedText(note, colour);
        return;
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text);
    ImGui::PopTextWrapPos();
}

RowClip WideRowClip() {
    const ImDrawList* dl = ImGui::GetWindowDrawList();
    const float left = ImGui::GetWindowPos().x;
    return {ImVec2(left, dl->GetClipRectMin().y), ImVec2(left + ImGui::GetWindowSize().x, dl->GetClipRectMax().y)};
}

void Section(const char* title) {
    if (!title || !title[0]) return;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    // Drawn across the whole row (the label column alone would clip a long
    // heading), as SettingsSection draws it; the row keeps only its height, so
    // the heading never widens the label column
    std::string upper(title);
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    cyxwiz::ui::FontScope font(cyxwiz::ui::Font::Medium);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const RowClip clip = WideRowClip();
    dl->PushClipRect(clip.min, clip.max);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, ImGui::GetColorU32(t.text_dim), upper.c_str());
    dl->PopClipRect();
    ImGui::Dummy(ImVec2(1.0f, ImGui::GetTextLineHeight()));
}

bool SectionToggle(const char* title, bool open) {
    if (!title || !title[0]) return open;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    std::string upper(title);
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    cyxwiz::ui::FontScope font(cyxwiz::ui::Font::Medium);
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
    ImGui::SetNextItemOpen(open, ImGuiCond_Always);
    // The row spans the columns, but ImGui keeps the title inside the label column: drawn with the
    // panel as its clip, as Section() draws its title, so a long heading is not cut
    const RowClip clip = WideRowClip();
    ImGui::PushClipRect(clip.min, clip.max, false);
    const bool now = ImGui::TreeNodeEx(upper.c_str(), ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                                          ImGuiTreeNodeFlags_NoAutoOpenOnLog |
                                                          ImGuiTreeNodeFlags_SpanAllColumns);
    ImGui::PopClipRect();
    ImGui::PopStyleColor();
    return now;
}

void Status(const char* key) {
    if (!g_frame.view) return;
    const Truth* truth = cyxwiz::properties_view::FindTruth(g_frame.view->truths, key ? key : "");
    if (!truth) return;
    if (g_frame.shown) g_frame.shown->insert(truth->canonical_key);
    ImGui::TableSetColumnIndex(2);
    if (!truth->chips.empty()) {
        // The first status names the row; the rest are in the hover text.
        const auto& chip = truth->chips.front();
        if (chip.kind == ChipKind::Ok) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(ChipColour(ChipKind::Ok), "%s", ICON_FA_CIRCLE_CHECK);
        } else if (g_frame.narrow) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(ChipColour(chip.kind), "%s", ICON_FA_CIRCLE);
        } else {
            Chip(chip);
        }
        TruthTooltip(*truth);
    }
    if (g_frame.details) DetailsRow(*truth);
}

void ReadOnly(const char* label, const std::string& value, const char* key) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    Label(label);
    ImGui::AlignTextToFramePadding();
    Value(value.empty() ? "(not set)" : value, t.text_bright);
    Status(key);
}

void Value(const std::string& text, const ImVec4& colour) {
    if (Breakable(text)) {
        BreakableText(text, colour);
        return;
    }
    if (HasGroupedNumber(text) && text.find('\n') == std::string::npos) {
        SpaceWrappedText(text, colour);
        return;
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

bool Disclosure(const char* label, bool open) {
    ImGui::SetNextItemOpen(open, ImGuiCond_Always);
    return ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_NoAutoOpenOnLog);
}

const ImVec4& ChipColour(ChipKind kind) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    switch (kind) {
        case ChipKind::Ok: return t.success;
        case ChipKind::Dialog: return t.pending;
        case ChipKind::Default:
        case ChipKind::Alias:
        case ChipKind::Stale:
        case ChipKind::Planned:
        case ChipKind::External: return t.warning;
        case ChipKind::Missing:
        case ChipKind::Conflict:
        case ChipKind::Unsupported:
        case ChipKind::Deprecated: return t.error;
        case ChipKind::Info: return t.info;
    }
    return t.info;
}

void Chip(const cyxwiz::properties_view::Chip& chip) {
    cyxwiz::ui::Chip(chip.text.c_str(), ChipColour(chip.kind));
}

}  // namespace gui::properties_rows
