// The Properties editor for a typed kernel (a "kernel" setting: Image Edges'
// custom kernel): its size, a classic kernel to start from, a grid of typed
// cells, and what its sum means. Stored as the text ReadKernel reads
// ("-1 0 1; -2 0 2; -1 0 1"), so a graph saved with the grid opens anywhere.

#include "properties.h"

#include "../core/image_cv_steps.h"
#include "properties_rows.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cstring>

namespace gui {

void Properties::RenderKernelRows(MLNode& node, const cyxwiz::properties_view::Setting& row) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const cyxwiz::ParameterDefinition& param = *row.param;
    cyxwiz::KernelGrid grid = cyxwiz::SplitKernelGrid(row.value);
    if (grid.rows == 0) cyxwiz::ResizeKernelGrid(grid, 3, 3);
    bool changed = false;

    // Size: rows x columns, typed, with - / + when the cell has room for both.
    properties_rows::Label("Size", false, "Rows and columns of the kernel, 1 to 31 each");
    {
        const ImGuiStyle& style = ImGui::GetStyle();
        const float field = ImGui::CalcTextSize("00").x + 2.0f * style.FramePadding.x;
        const float times = ImGui::CalcTextSize("\xC3\x97").x + 2.0f * t.space_sm;
        const float with_steps = 2.0f * (field + 2.0f * (ImGui::GetFrameHeight() + style.ItemInnerSpacing.x)) + times;
        const int step = ImGui::GetContentRegionAvail().x >= with_steps ? 1 : 0;
        int rows = grid.rows, cols = grid.cols;
        const bool rows_changed = cyxwiz::ui::NumberField("##rows", &rows, 1, cyxwiz::kFilterKernelMaxSide, step,
                                                          field, "Rows");
        ImGui::SameLine(0.0f, t.space_sm);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "\xC3\x97");
        ImGui::SameLine(0.0f, t.space_sm);
        const bool cols_changed = cyxwiz::ui::NumberField("##cols", &cols, 1, cyxwiz::kFilterKernelMaxSide, step,
                                                          field, "Columns");
        if (rows_changed || cols_changed) {
            cyxwiz::ResizeKernelGrid(grid, rows, cols);
            changed = true;
        }
    }
    properties_rows::Status(param.name.c_str());

    properties_rows::Label("Start from", false, "Copy a classic kernel into the grid, then change it");
    if (ImGui::BeginCombo("##start", "Pick a kernel to copy...")) {
        for (const auto& preset : cyxwiz::EdgeKernelPresets()) {
            if (ImGui::Selectable(preset.name)) {
                grid = cyxwiz::SplitKernelGrid(preset.text);
                // A kernel that is its own transpose runs on its own (see EdgeKernelPresets).
                if (node.type == NodeType::ImageEdges) node.parameters["custom_use"] = preset.pair ? "pair" : "single";
                changed = true;
            }
        }
        ImGui::EndCombo();
    }

    // The cells, or the text for a kernel too wide to show as a grid here.
    const std::string text_key = std::to_string(node.id) + ":" + param.name;
    const bool as_text_chosen = kernel_as_text_.count(text_key) > 0;
    bool reset_in_label = false;
    const bool reset = row.differs_from_default &&
                       properties_rows::LabelWithReset(row.label.c_str(), row.required, param.description.c_str(),
                                                       ("Reset to default: " + param.default_value).c_str(),
                                                       &reset_in_label);
    if (!row.differs_from_default) properties_rows::Label(row.label.c_str(), row.required, param.description.c_str());
    const float gap = t.space_xs;
    const float avail = ImGui::GetContentRegionAvail().x;
    const float cell = std::min(52.0f, (avail - gap * static_cast<float>(grid.cols - 1)) / static_cast<float>(grid.cols));
    const float narrowest = ImGui::CalcTextSize("-10").x + 2.0f * ImGui::GetStyle().FramePadding.x;
    const bool fits = cell >= narrowest;
    if (!as_text_chosen && fits) {
        const int centre_row = grid.rows / 2, centre_col = grid.cols / 2;
        for (int r = 0; r < grid.rows; ++r) {
            for (int c = 0; c < grid.cols; ++c) {
                std::string& value = grid.cells[static_cast<size_t>(r * grid.cols + c)];
                float number = 0.0f;
                const bool ok = cyxwiz::KernelCellNumber(value, number);
                ImVec4 fill = r == centre_row && c == centre_col ? t.bg_raised : t.bg_input;
                if (!ok) fill = ImVec4(t.error.x, t.error.y, t.error.z, 0.35f);
                ImGui::PushID(r * grid.cols + c);
                ImGui::PushStyleColor(ImGuiCol_FrameBg, fill);
                if (c > 0) ImGui::SameLine(0.0f, gap);
                char buf[32];
                std::strncpy(buf, value.c_str(), sizeof(buf) - 1);
                buf[sizeof(buf) - 1] = '\0';
                ImGui::SetNextItemWidth(cell);
                if (ImGui::InputText("##cell", buf, sizeof(buf), ImGuiInputTextFlags_CharsScientific)) {
                    value = buf;
                    changed = true;
                }
                ImGui::PopStyleColor();
                if (ImGui::IsItemHovered())
                    cyxwiz::ui::Tooltip(("Row " + std::to_string(r + 1) + ", column " + std::to_string(c + 1) +
                                         (r == centre_row && c == centre_col ? " (the centre: on the pixel)" : ""))
                                            .c_str());
                ImGui::PopID();
            }
        }
    } else {
        // The stored text as typed, not the grid: a short row or a word stays visible and
        // validation names it, instead of a 0 quietly filling it.
        const std::string text = cyxwiz::KernelTextAsLines(row.value);
        char buf[4096];
        std::strncpy(buf, text.c_str(), sizeof(buf) - 1);
        buf[sizeof(buf) - 1] = '\0';
        const float lines = static_cast<float>(std::clamp(grid.rows, 3, 8));
        if (ImGui::InputTextMultiline("##text", buf, sizeof(buf),
                                      ImVec2(avail, ImGui::GetTextLineHeight() * lines + 8.0f))) {
            node.parameters[param.name] = cyxwiz::KernelLinesAsText(buf);
            NotifyEdited();
        }
    }
    if (fits) {
        if (cyxwiz::ui::LinkButton(as_text_chosen ? "Edit as grid" : "Edit as text")) {
            if (as_text_chosen) kernel_as_text_.erase(text_key);
            else kernel_as_text_.insert(text_key);
        }
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted("Too wide for a grid here: one row per line, numbers split by spaces");
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    }
    const std::string sum = cyxwiz::KernelSumText(grid);
    ImGui::PushStyleColor(ImGuiCol_Text, row.validation_error.empty() ? t.text_dim : t.error);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(row.validation_error.empty() ? sum.c_str() : row.validation_error.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    // No room for the arrow beside the label: a link under the grid instead.
    const bool reset_below = row.differs_from_default && !reset_in_label && cyxwiz::ui::LinkButton("Reset to default");
    if (reset || reset_below) {
        grid = cyxwiz::SplitKernelGrid(param.default_value);
        changed = true;
    }

    if (changed) {
        node.parameters[param.name] = cyxwiz::JoinKernelGrid(grid);
        NotifyEdited();
    }
}

}  // namespace gui
