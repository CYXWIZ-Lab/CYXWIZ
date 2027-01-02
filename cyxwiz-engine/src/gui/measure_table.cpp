#include "measure_table.h"

#include "../core/run_measure.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace cyxwiz::ui {

namespace {

void RightText(const std::string& text, const ImVec4& colour) {
    const float room = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, room));
    ImGui::TextColored(colour, "%s", text.c_str());
}

void Row(const RunMeasureTable::Row& row, const ImVec4& name, const ImVec4& cells) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextColored(name, "%s", row.name.c_str());
    for (const std::string& cell : row.cells) {
        ImGui::TableNextColumn();
        RightText(cell, cells);
    }
}

}  // namespace

void MeasureTable(const char* id, const RunMeasureTable& table) {
    const Tokens& t = CurrentTokens();
    const int columns = static_cast<int>(table.columns.size()) + 1;
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(12.0f, 6.0f));
    // Between the window's tone and a card's: it shows on both.
    const ImVec4 rows = Mix(t.bg_window, t.bg_panel, 0.35f);
    ImGui::PushStyleColor(ImGuiCol_TableRowBg, rows);
    ImGui::PushStyleColor(ImGuiCol_TableRowBgAlt, rows);
    if (ImGui::BeginTable(id, columns, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg |
                                           ImGuiTableFlags_NoSavedSettings)) {
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 0.46f);
        for (const std::string& column : table.columns)
            ImGui::TableSetupColumn(column.c_str(), ImGuiTableColumnFlags_WidthStretch, 0.18f);
        ImGui::TableNextRow();
        ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, ToU32(Mix(t.bg_window, t.bg_panel, 0.65f)));
        ImGui::TableNextColumn();
        ImGui::TextColored(t.text_dim, "%s", table.row_title.c_str());
        for (const std::string& column : table.columns) {
            ImGui::TableNextColumn();
            RightText(column, t.text_dim);
        }
        for (const RunMeasureTable::Row& row : table.rows) Row(row, t.text, t.text_bright);
        if (!table.chance.cells.empty()) Row(table.chance, t.text_dim, t.text_dim);
        ImGui::EndTable();
    }
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar();
    if (!table.warning.empty()) NoticeLine(table.warning, t.caution);
}

}  // namespace cyxwiz::ui
