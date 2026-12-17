// The decision boundary in the shared plot view (TOFIX134, decision boundary
// slice S1, approved mockup 2026-12-09): the grid's cells in their predicted
// class's colour laid over the plot background (by how sure the model is,
// or flat), a line where the decision changes, the rows on top coloured by
// their true class (the PCA map: by the predicted class) with the wrong ones
// ringed, a hover card, the legend and the caption. Colours are the theme's.

#include "plot_view.h"

#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace cyxwiz::plot {

void PlotView::DrawBoundary(ImVec2 size) {
    if (!data_.boundary) return;
    const BoundaryMap& m = *data_.boundary;
    const ui::Tokens& t = ui::CurrentTokens();
    const bool pca = m.view == BoundaryView::PcaMap;
    const auto class_name = [&m](int c) {
        return c >= 0 && static_cast<size_t>(c) < m.classes.size() ? m.classes[static_cast<size_t>(c)] : std::string("unknown");
    };

    // Below the plot: the legend (its items wrap as ui::FlowRow puts them)
    // and the caption, measured so neither is cut.
    const ImGuiStyle& style = ImGui::GetStyle();
    const float line = ImGui::GetTextLineHeightWithSpacing();
    const float box = ImGui::GetTextLineHeight() * 0.7f;
    char wrong[96];
    std::snprintf(wrong, sizeof(wrong), "wrong prediction (%zu of %zu)", m.wrong, m.rows_counted);
    std::vector<float> legend_items;  // each item's width, in drawing order
    const auto swatch_w = [&](const std::string& text) { return box + style.ItemInnerSpacing.x + ImGui::CalcTextSize(text.c_str()).x; };
    for (const auto& name : m.classes) legend_items.push_back(swatch_w(name));
    legend_items.push_back(ImGui::CalcTextSize(pca ? "colour = predicted class" : "dot colour = true class").x);
    legend_items.push_back(swatch_w(wrong));
    if (!pca) legend_items.push_back(swatch_w("where the decision changes"));
    int legend_lines = 1;
    for (float x = -1.0f; const float w : legend_items) {
        if (x >= 0.0f && x + style.ItemSpacing.x + w > size.x) {
            ++legend_lines;
            x = w;
        } else {
            x = x < 0.0f ? w : x + style.ItemSpacing.x + w;
        }
    }
    const float legend_h = legend_ ? line * static_cast<float>(legend_lines) : 0.0f;
    const float caption_h = ImGui::CalcTextSize(m.caption.c_str(), nullptr, false, std::max(50.0f, size.x)).y;
    ImVec2 plot_size(size.x, std::max(140.0f, size.y - legend_h - caption_h - style.ItemSpacing.y * 3.0f));

    const ImPlotFlags flags = ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoMouseText | ImPlotFlags_NoLegend;
    if (ImPlot::BeginPlot("##boundary", plot_size, flags)) {
        ImPlot::SetupAxes(m.x_label.c_str(), m.y_label.c_str());
        ImPlot::SetupAxesLimits(m.x_min, m.x_max, m.y_min, m.y_max, fit_ ? ImPlotCond_Always : ImPlotCond_Once);
        fit_ = false;
        ImPlot::PushPlotClipRect();
        ImDrawList* dl = ImPlot::GetPlotDrawList();

        // The cells: runs of one class and strength along each grid row.
        if (m.grid > 0 && m.cell_class.size() == static_cast<size_t>(m.grid) * static_cast<size_t>(m.grid)) {
            const size_t g = static_cast<size_t>(m.grid);
            const double dx = (m.x_max - m.x_min) / m.grid, dy = (m.y_max - m.y_min) / m.grid;
            for (size_t r = 0; r < g; ++r) {
                for (size_t c = 0; c < g;) {
                    const size_t at = r * g + c;
                    size_t end = c + 1;
                    while (end < g && m.cell_class[r * g + end] == m.cell_class[at] && m.cell_shade[r * g + end] == m.cell_shade[at]) ++end;
                    const ImVec2 a = ImPlot::PlotToPixels(m.x_min + dx * static_cast<double>(c), m.y_min + dy * static_cast<double>(r + 1));
                    const ImVec2 b = ImPlot::PlotToPixels(m.x_min + dx * static_cast<double>(end), m.y_min + dy * static_cast<double>(r));
                    const ImVec4 colour = ui::Mix(t.plot_bg, ColourOf(static_cast<size_t>(m.cell_class[at])),
                                                  BoundaryShadeAlpha(m.shading, m.cell_shade[at]));
                    // Half a pixel over each side: no seams between rows.
                    dl->AddRectFilled(ImVec2(std::floor(a.x), std::floor(a.y)), ImVec2(std::ceil(b.x) + 0.5f, std::ceil(b.y) + 0.5f),
                                      ui::ToU32(colour));
                    c = end;
                }
            }
            const ImU32 edge = ui::ToU32(t.text);
            for (size_t i = 0; i + 3 < m.edges.size(); i += 4)
                dl->AddLine(ImPlot::PlotToPixels(m.edges[i], m.edges[i + 1]), ImPlot::PlotToPixels(m.edges[i + 2], m.edges[i + 3]), edge, 1.6f);
        }

        // The rows on top; the wrong ones ringed.
        const float radius = m.test_rows ? 4.6f : 3.4f;
        const ImU32 outline = ui::ToU32(t.plot_bg);
        const ImU32 ring = ui::ToU32(t.error);
        for (const auto& pt : m.points) {
            const int cls = pca || pt.truth < 0 ? pt.predicted : pt.truth;
            ImVec4 fill = ColourOf(static_cast<size_t>(std::max(0, cls)));
            if (!m.test_rows) fill.w = 0.85f;
            const ImVec2 at = ImPlot::PlotToPixels(pt.x, pt.y);
            dl->AddCircleFilled(at, radius, ui::ToU32(fill));
            dl->AddCircle(at, radius, outline, 0, 1.0f);
        }
        for (const auto& pt : m.points)
            if (pt.Wrong()) dl->AddCircle(ImPlot::PlotToPixels(pt.x, pt.y), 8.0f, ring, 0, 1.6f);

        // Hover: the row under the mouse, else the cell.
        if (ImPlot::IsPlotHovered()) {
            const ImVec2 mouse = ImGui::GetMousePos();
            int best = -1;
            float best_d = 10.0f * 10.0f;
            for (size_t i = 0; i < m.points.size(); ++i) {
                const ImVec2 at = ImPlot::PlotToPixels(m.points[i].x, m.points[i].y);
                const float d = (at.x - mouse.x) * (at.x - mouse.x) + (at.y - mouse.y) * (at.y - mouse.y);
                if (d <= best_d) {
                    best_d = d;
                    best = static_cast<int>(i);
                }
            }
            // "x1 1.326 · x2 0.3621": each name dim and its value as their own
            // items, so the item spacing parts them (one space ran them together).
            const auto coords = [&t](const std::string& x_name, double x, const std::string& y_name, double y, int digits) {
                char value[48];
                ImGui::TextColored(t.text_dim, "%s", x_name.c_str());
                ImGui::SameLine();
                std::snprintf(value, sizeof(value), "%.*g", digits, x);
                ImGui::TextUnformatted(value);
                ImGui::SameLine();
                ImGui::TextColored(t.text_dim, "\xC2\xB7 %s", y_name.c_str());
                ImGui::SameLine();
                std::snprintf(value, sizeof(value), "%.*g", digits, y);
                ImGui::TextUnformatted(value);
            };
            if (best >= 0) {
                const BoundaryPoint& pt = m.points[static_cast<size_t>(best)];
                ImGui::BeginTooltip();
                ImGui::Text("%s %zu", m.test_rows ? "Test row" : "Training row", pt.row);
                if (pt.truth >= 0) {
                    ImGui::Text("true %s \xC2\xB7 predicted %s", class_name(pt.truth).c_str(), class_name(pt.predicted).c_str());
                    if (pt.Wrong()) {
                        ImGui::SameLine();
                        ImGui::TextColored(t.error, "wrong");
                    }
                } else {
                    ImGui::Text("predicted %s (its class is not known)", class_name(pt.predicted).c_str());
                }
                if (pca) coords("PC1", pt.x, "PC2", pt.y, 3);
                else coords(m.x_feature, pt.x, m.y_feature, pt.y, 4);
                ImGui::EndTooltip();
            } else if (m.grid > 0) {
                const ImPlotPoint at = ImPlot::GetPlotMousePos();
                const double fx = (at.x - m.x_min) / (m.x_max - m.x_min), fy = (at.y - m.y_min) / (m.y_max - m.y_min);
                if (fx >= 0 && fx < 1 && fy >= 0 && fy < 1) {
                    const size_t g = static_cast<size_t>(m.grid);
                    const size_t cell = static_cast<size_t>(fy * m.grid) * g + static_cast<size_t>(fx * m.grid);
                    ImGui::BeginTooltip();
                    ImGui::Text("The model predicts %s", class_name(m.cell_class[cell]).c_str());
                    if (std::isfinite(m.cell_confidence[cell])) ImGui::Text("%.0f%% sure", m.cell_confidence[cell] * 100.0);
                    coords(m.x_feature, at.x, m.y_feature, at.y, 4);
                    if (!m.held.empty()) ImGui::TextColored(t.text_dim, "the other features as the caption says");
                    ImGui::EndTooltip();
                }
            }
        }
        ImPlot::PopPlotClipRect();
        ImPlot::EndPlot();
    }

    // The legend (Legend in the toolbar hides it): the classes, what the dot
    // colour is, the ring, the line.
    if (legend_) {
        ImDrawList* wl = ImGui::GetWindowDrawList();
        ui::FlowRow row(ImGui::GetCursorPosX() + size.x);
        const auto swatch = [&](const std::string& text, int kind, const ImVec4& colour) {
            // kind 0: a filled square, 1: a ring, 2: a line.
            row.Next(swatch_w(text));
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float cy = p.y + ImGui::GetTextLineHeight() * 0.5f;
            if (kind == 0) wl->AddRectFilled(ImVec2(p.x, cy - box * 0.5f), ImVec2(p.x + box, cy + box * 0.5f), ui::ToU32(colour), 2.0f);
            else if (kind == 1) wl->AddCircle(ImVec2(p.x + box * 0.5f, cy), box * 0.5f, ui::ToU32(colour), 0, 1.6f);
            else wl->AddLine(ImVec2(p.x, cy), ImVec2(p.x + box, cy), ui::ToU32(colour), 1.6f);
            ImGui::Dummy(ImVec2(box, ImGui::GetTextLineHeight()));
            ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
            ImGui::TextUnformatted(text.c_str());
        };
        const auto note = [&](const char* text) {
            row.Next(ImGui::CalcTextSize(text).x);
            ImGui::TextColored(t.text_dim, "%s", text);
        };
        for (size_t i = 0; i < m.classes.size(); ++i) swatch(m.classes[i], 0, ColourOf(i));
        note(pca ? "colour = predicted class" : "dot colour = true class");
        swatch(wrong, 1, t.error);
        if (!pca) swatch("where the decision changes", 2, t.text);
    }

    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + size.x);
    ImGui::TextColored(t.text_dim, "%s", m.caption.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace cyxwiz::plot
