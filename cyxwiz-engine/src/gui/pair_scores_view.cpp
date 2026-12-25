#include "pair_scores_view.h"

#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>

namespace cyxwiz::pair_scores_view {

namespace {

struct Colours {
    ImVec4 other, same, threshold;
};
Colours ColoursOf(const ui::Tokens& t) { return {t.text_dim, t.success, t.caution}; }

}  // namespace

void Key(const PairScoresChart& chart) {
    const ui::Tokens& t = ui::CurrentTokens();
    const Colours colours = ColoursOf(t);
    ui::FlowRow row;
    row.Next(ImGui::CalcTextSize(chart.title.c_str()).x);
    ImGui::TextColored(t.text_dim, "%s", chart.title.c_str());
    ui::Tooltip(chart.help.c_str());
    const float stroke = ImGui::GetFontSize();
    const auto key = [&](const ImVec4& colour, const char* name) {
        row.Next(stroke + t.space_xs + ImGui::CalcTextSize(name).x);
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float middle = at.y + ImGui::GetTextLineHeight() * 0.5f;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, middle - 1.5f), ImVec2(at.x + stroke, middle + 1.5f),
                                                  ImGui::GetColorU32(colour));
        ImGui::Dummy(ImVec2(stroke, ImGui::GetTextLineHeight()));
        ImGui::SameLine(0.0f, t.space_xs);
        ImGui::TextColored(t.text_dim, "%s", name);
    };
    key(colours.other, chart.other_name.c_str());
    key(colours.same, chart.same_name.c_str());
    key(colours.threshold, "threshold");
}

void Plot(const char* id, const PairScoresChart& chart, float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    const Colours colours = ColoursOf(t);
    if (!ImPlot::BeginPlot(id, ImVec2(-1, height), ImPlotFlags_NoMenus | ImPlotFlags_NoLegend | ImPlotFlags_NoFrame))
        return;
    ImPlot::SetupAxes(chart.axis.c_str(), nullptr, ImPlotAxisFlags_NoGridLines,
                      ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_Lock);
    // A marked pair can be further apart than every Test pair.
    double from = chart.from, to = chart.to;
    if (chart.mark) {
        const double room = 0.05 * (to - from);
        if (chart.mark->score < from) from = chart.mark->score - room;
        if (chart.mark->score > to) to = chart.mark->score + room;
    }
    ImPlot::SetupAxesLimits(from, to, 0.0, 1.08, ImPlotCond_Always);
    const int n = static_cast<int>(chart.at.size());
    const auto area = [&](const char* name, const std::vector<double>& values, const ImVec4& colour) {
        ImPlot::SetNextFillStyle(ui::WithAlpha(colour, 0.45f));
        ImPlot::PlotShaded(name, chart.at.data(), values.data(), n, 0.0);
        ImPlot::SetNextLineStyle(colour, 1.5f);
        ImPlot::PlotLine(name, chart.at.data(), values.data(), n);
    };
    area("##other", chart.other, colours.other);
    area("##same", chart.same, colours.same);
    ImPlot::SetNextLineStyle(colours.threshold, 2.0f);
    ImPlot::PlotInfLines("##threshold", &chart.threshold, 1);
    if (chart.mark) {
        // On the axis itself, so half of it is outside the plot's own area.
        const ImVec2 at = ImPlot::PlotToPixels(chart.mark->score, 0.0);
        const float radius = ImGui::GetFontSize() * 0.4f;
        ImDrawList* draw = ImPlot::GetPlotDrawList();
        draw->AddCircleFilled(at, radius + 1.5f, ui::ToU32(t.text_bright));
        draw->AddCircleFilled(at, radius, ui::ToU32(chart.mark->same ? colours.same : colours.threshold));
        const ImVec2 text = ImGui::CalcTextSize(chart.mark->text.c_str());
        const ImVec2 left = ImPlot::GetPlotPos();
        const float right = left.x + ImPlot::GetPlotSize().x;
        draw->AddText(ImVec2(std::clamp(at.x - text.x * 0.5f, left.x, std::max(left.x, right - text.x)),
                             at.y - radius - text.y - 4.0f),
                      ui::ToU32(t.text_bright), chart.mark->text.c_str());
    }
    ImPlot::EndPlot();
}

}  // namespace cyxwiz::pair_scores_view
