#pragma once

// Shared building blocks for CyxWiz screens (Engine and Installer), promoted
// from the reference screens of tofix119 C and tofix121 (TOFIX129 step 0.5).
// Every helper reads the tokens (ui_tokens.h) and never types a colour.
//
//   SectionHeader   title with a muted subtitle on one line
//   BeginCard/EndCard   one bordered card per real-world object
//   KeyValueTable   the Details block: two pairs per line, wrapped values
//   FactsTable      a dialog's facts: one pair per line, no lines
//   StatusText/StatusChip/StatusLegend   the shared status vocabulary
//   Tooltip/HelpMarker   delayed tooltip, also on disabled items
//   SearchField     text field with a magnifier hint
//   FlowRow         toolbar items that wrap to the next line when they do not fit
//   EmptyState      what to do next when there is nothing to show
//   SheetTiles/SheetCountMark/SheetTooltip   an image's channels as named tiles
//   BeginDialog/EndDialog   sized, centred modal with a scrolling body and fixed footer
//   ConfirmDialog/MessageDialog   one-call modals with the shared button order

#include "ui_tokens.h"

#include <imgui.h>

#include <cstddef>
#include <initializer_list>
#include <string>
#include <vector>

namespace cyxwiz::ui {

void SectionHeader(const char* title, const char* subtitle = nullptr);

// A card is a bordered child with window padding that grows with its
// content. Always pair with EndCard. `id` must be a stable identity (a
// device name, a pack id), never a loop index. `raised`: a step lighter than a
// popup's surface (a card inside a popup or a panel card, which would otherwise
// share its tone). `width` 0: the full width; else that width (a card of a
// few lines that would read badly stretched across a wide panel).
void BeginCard(const char* id, bool raised = false, float width = 0.0f);
void EndCard();
// Header line inside a card: title, muted subtitle, optional status at the right.
void CardHeader(const char* title, const char* subtitle = nullptr, const StatusStyle* status = nullptr);

struct KeyValue {
    std::string key;
    std::string value;
};
// Skips rows with an empty value. `pairs_per_line` is 1 or 2. With
// `copy_on_click`, clicking a value copies it and says so.
void KeyValueTable(const char* id, const std::vector<KeyValue>& rows, int pairs_per_line = 2,
                   bool copy_on_click = false);

// One muted key and its wrapped value per line, without lines (a dialog's
// facts: what a file holds, what an export wrote). Skips empty values.
void FactsTable(const char* id, const std::vector<KeyValue>& rows);

// Icon and word in the status colour. `text` replaces the standard word.
void StatusText(Status status, const char* text = nullptr);
// Tinted pill with a dot and the word; `text` replaces the standard word.
void StatusChip(Status status, const char* text = nullptr);
// "Status:" followed by the icon and word of each status, muted.
void StatusLegend(std::initializer_list<Status> statuses);
// Tinted pill with a dot and `text` in any colour (a truth status, an
// implementation state). After SameLine it moves to the next line when the
// room left is too small; it wraps only when a whole line is. `ChipWidth` is
// the width it will take on one line.
void Chip(const char* text, const ImVec4& colour);
float ChipWidth(const char* text);

// A card's title and a muted subtitle on one line; a pill or buttons may
// follow on the same line (CardHeader draws a line under itself).
void CardTitle(const char* title, const char* subtitle = nullptr);
// A thin rounded bar: `fraction` of the width in `colour` over the raised
// surface. `width` <= 0 fills the line.
void ProgressLine(float fraction, const ImVec4& colour, float width = -1.0f, float height = 6.0f);
// A figure card (the Training Dashboard's): a dot and the label, the value
// large (`tooltip` on hover), then up to three lines that wrap in a narrow
// card; null or empty lines are left out.
void KpiCard(const char* id, const char* label, const ImVec4& dot, const char* value, const char* tooltip,
             const char* line1, const ImVec4& line1_colour, const char* line2, const ImVec4& line2_colour,
             const char* line3 = nullptr, const ImVec4& line3_colour = ImVec4(0, 0, 0, 0));

// Text wrapped at the right edge of the area, also inside a word that is
// wider than the line (a path, a cache key): there it breaks after a \ or /
// when it can, else between characters. ImGui's wrap leaves such a word
// running past the edge. One item (a group), so hover and click see all of it.
void TextWrapAnywhere(const std::string& text, const ImVec4& colour);

// `text` as it fits in `width`: too long, its middle gives way to an ellipsis
// (the names of a folder's files often differ at their ends).
std::string FitInMiddle(const std::string& text, float width);

// Shown after the usual delay, also over disabled items, wrapped at 420 px.
void Tooltip(const char* text);
// A muted "(?)" that shows `text` on hover.
void HelpMarker(const char* text);

// Puts the next item, `width` wide, at the right edge of this line when it
// fits after the last item; otherwise on the next line, so nothing overlaps
// in a narrow window. Returns true when it stayed on this line.
bool SameLineRight(float width, float gap = 12.0f);

// Returns true when the text changed. `width` 0 = fill the line; `flags`
// are ImGui's InputText flags (e.g. Esc clears the text).
bool SearchField(const char* id, char* buffer, size_t size, const char* hint = "Search", float width = 0.0f,
                 ImGuiInputTextFlags flags = 0);

// Toolbar items that wrap: call Next(item_width) before drawing each item;
// the item stays on the current line when it fits, else starts a new one.
struct FlowRow {
    explicit FlowRow(float right_edge = 0.0f);
    bool Next(float item_width);  // returns true when a new line was started
    float right;
    bool first = true;
};

// Two-pane analysis panel: settings at the left on the panel tone, a drag
// handle, results on the window background; no outlines on either side.
//   ui::BeginSettingsColumn("roc_auc", 300.0f);
//   ...settings...
//   ui::BeginResultsArea();
//   ...results...
//   ui::EndResultsArea();
// The column starts `default_width` wide; dragging the handle changes it for
// the session (kept per id), between 200 px and 60% of the panel.
void BeginSettingsColumn(const char* id, float default_width);
void BeginResultsArea();  // ends the settings column and draws the handle
void EndResultsArea();
// Muted upper-case label that starts a group of settings.
void SettingsSection(const char* title);
// Field label above the next item; the item then fills the line, so a long
// label never clips. Give the item a "##" id.
void FieldLabel(const char* label);
// Inset list (column checkboxes) on the input tone, no outline. `height` 0
// grows with the content.
void BeginInsetList(const char* id, float height = 0.0f);
void EndInsetList();

// A number the user types (owner rule 2026-10-21: no drag or slider inputs,
// they skip values). The field shows the value in use; typing edits a draft
// that is applied on Enter or when the field is left, clamped to min .. max
// (the range shows on hover). `step` > 0 adds styled - / + buttons. True when
// the value changed.
struct NumberFieldOptions {
    double min = -1e300;
    double max = 1e300;
    double step = 0.0;            // 0: no - / + buttons
    const char* format = "%.2f";
    float width = 80.0f;          // the field, without the buttons
    const char* hint = nullptr;   // hover text before the range
};
// A NaN is a number nobody has given yet: the field is empty, and its buttons
// start from 0.
bool NumberField(const char* id, double* value, const NumberFieldOptions& options = {});
bool NumberField(const char* id, float* value, const NumberFieldOptions& options = {});
bool NumberField(const char* id, int* value, int min, int max, int step = 0, float width = 60.0f, const char* hint = nullptr);

// A short text the user types (a name, a list of numbers): like NumberField,
// typing edits a draft that is applied on Enter or when the field is left, so
// what is checked or made unique is the finished text, not each keystroke.
// `width` 0 fills the row. True when the text changed.
bool TextField(const char* id, std::string* value, float width = 0.0f, const char* hint = nullptr);

// A colour the user types: a swatch (a click opens a picker), a hex field
// (#RRGGBB, or #RRGGBBAA with alpha) applied on Enter or when left, and R, G,
// B (and A) as typed 0 .. 255 numbers with - / + steps (owner rule
// 2026-10-21, no drag fields). True when the colour changed.
bool ColourField(const char* id, ImVec4* colour, bool with_alpha = false);

// Centred empty state: icon (may be empty), title, muted hint.
void EmptyState(const char* icon, const char* title, const char* hint = nullptr);
// A tinted line across the area with a dot in `tone` and wrapped text: a
// notice about what is shown (a frozen copy of removed data).
void NoticeLine(const std::string& text, const ImVec4& tone);

struct DialogOptions {
    ImVec2 size = ImVec2(560.0f, 400.0f);      // first size, clamped to 92% of the work area
    ImVec2 min_size = ImVec2(420.0f, 240.0f);
    bool resizable = true;
    bool* open = nullptr;                      // title-bar close box when set
};
// Danger: the destructive answer of a ChoiceDialog ("Don't save").
enum class DialogResult { None, Primary, Secondary, Danger };

// Call ImGui::OpenPopup(title) once, then every frame:
//   if (BeginDialog(title, options)) { ...body... ; result = EndDialog("Save"); }
// The body scrolls above a fixed footer with Primary then Secondary.
bool BeginDialog(const char* title, const DialogOptions& options = {});
// `close_on_primary` false keeps the dialog open after Primary (a step of a
// multi-step dialog: Check, then Create).
DialogResult EndDialog(const char* primary_label, const char* secondary_label = "Cancel",
                       bool primary_enabled = true, const char* primary_disabled_reason = nullptr,
                       bool danger = false, bool close_on_primary = true);

// One-call confirmation: wrapped message, optional bullets, then the action
// (Primary, or Danger when `danger`) and Cancel. Call OpenPopup(title) once.
DialogResult ConfirmDialog(const char* title, const char* message, const char* confirm_label,
                           bool danger = false, const std::vector<std::string>& bullets = {});
// One-call question with three answers, in the Close dialog's order: the
// action (Primary) and the destructive answer (Danger) on the left, the way
// back (Secondary, also Escape) on the right; for example Save, Don't save
// and Keep working. `error`, when not empty, says above the buttons why the
// last answer did not work. Any answer closes the dialog; to ask again, call
// OpenPopup(title) again. Call OpenPopup(title) once to show it.
DialogResult ChoiceDialog(const char* title, const char* message, const char* primary_label,
                          const char* danger_label, const char* secondary_label, const std::string& error = {});
// An image that is neither grey nor RGB is a sheet of tiles: the colour
// picture, then each further channel in grey with its name.
struct SheetTile {
    ImTextureID texture = 0;
    std::string name;
};
// The tiles left to right, each `width` wide (height = width x aspect) with
// its name under it; they wrap at the content width, or after `per_row`
// tiles when that is not 0.
void SheetTiles(const std::vector<SheetTile>& tiles, float width, float aspect, size_t per_row = 0);
// "+N" in the bottom-right corner of a thumbnail drawn from p0 to p1 that
// shows only a sheet's first tile.
void SheetCountMark(ImDrawList* draw_list, const ImVec2& p1, size_t more);
// The whole sheet beside the pointer, for the item just drawn.
void SheetTooltip(const std::vector<SheetTile>& tiles, float aspect);

// One-call notice with an OK button. Returns true when dismissed.
bool MessageDialog(const char* title, const char* message);

}  // namespace cyxwiz::ui
