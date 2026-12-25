#pragma once

// The Properties panel's settings rows (TOFIX129 A7): one table per group,
// label column, editor column, status column. Every editor in the panel -
// the metadata-driven one and the per-node custom ones - draws its rows
// through these calls, so the truth chip of a setting appears on its row
// wherever the row is drawn, and the panel knows which truths were shown.
//
//   {
//     properties_rows::Rows rows("##training");
//     properties_rows::Label("Epochs");
//     if (ImGui::InputInt("##epochs", &epochs)) ...;
//     properties_rows::Status("epochs");
//   }

#include "../core/properties_presentation.h"

#include <imgui.h>

#include <set>
#include <string>

namespace gui::properties_rows {

// Called by the panel once per frame before any row: the view the truths
// come from, the set that collects the keys whose truth was drawn, and
// whether the provenance and message are shown under the rows.
void BeginFrame(const cyxwiz::properties_view::View* view,
                std::set<std::string>* shown_keys,
                bool show_details);

// One table of rows; draws nothing when the table cannot open (`ok` false).
struct Rows {
    explicit Rows(const char* id);
    ~Rows();
    Rows(const Rows&) = delete;
    Rows& operator=(const Rows&) = delete;
    bool ok = false;
};

// Starts a row: the label cell (with " *" when required and `tooltip` on
// hover), then moves to the editor cell with the next item filling it.
void Label(const char* label, bool required = false, const char* tooltip = nullptr);
// Label() with a reset arrow (hover: `reset_tooltip`) after the label text,
// when it fits in the label cell, so the editor keeps its full width. Returns
// whether it was clicked; *drawn says whether it fit (else the caller draws
// its own beside the editor).
bool LabelWithReset(const char* label, bool required, const char* tooltip, const char* reset_tooltip, bool* drawn);
// A note on its own row, in line with the editors (a hint under a setting):
// muted, or in `colour`.
void Note(const char* text);
void Note(const char* text, const ImVec4& colour);
// The clip for something a cell draws across the whole row: the panel's width,
// the column's visible height range, so it is not drawn over the panel's title or
// tabs when the row scrolls past the top.
struct RowClip {
    ImVec2 min;
    ImVec2 max;
};
RowClip WideRowClip();
// A heading row that starts a group of settings ("ROBUSTNESS (TRAINING)").
void Section(const char* title);
// Section() with an arrow that opens and closes it: returns the new open state
// (the caller keeps it and draws the section's rows only when open).
bool SectionToggle(const char* title, bool open);
// The status cell for the setting `key`: its truth chip, with the provenance
// and message on hover, and under the row when details are shown. Call after
// the editor, once per row.
void Status(const char* key);
// A read-only value row: label, value text, the status of `key`.
void ReadOnly(const char* label, const std::string& value, const char* key);
// A value in the editor cell, wrapped at the cell: a path or a name without
// spaces breaks after / \ _ - . instead of letter by letter.
void Value(const std::string& text, const ImVec4& colour);

// "> Details" as the Engine's other tree rows: returns the new open state
// (the caller keeps it, so it can be per node). Draws nothing below itself.
bool Disclosure(const char* label, bool open);

// A chip in the shared status colours.
void Chip(const cyxwiz::properties_view::Chip& chip);
const ImVec4& ChipColour(cyxwiz::properties_view::ChipKind kind);

}  // namespace gui::properties_rows
