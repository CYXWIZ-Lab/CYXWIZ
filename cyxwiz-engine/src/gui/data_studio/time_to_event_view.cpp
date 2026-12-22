#include "time_to_event_view.h"

#include "../../core/engine_config.h"
#include "../../core/explore_presentation.h"
#include "../../core/session_query_service.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz {

namespace {

QueryResult RunNow(const QueryRequest& r) { return SessionQueryService::Instance().RunNow(r); }

bool Measurable(const ProfiledColumn& c) { return c.numeric && std::isfinite(c.min) && std::isfinite(c.max) && c.max > c.min; }

// A column holding only 0 and 1 (an event column), or only one of them (every
// row an event, or every row censored).
bool ZeroOne(const ProfiledColumn& c) {
    if (!c.numeric) return false;
    if (c.facts.distinct == 2) return c.min == 0.0 && c.max == 1.0;
    return c.facts.distinct == 1 && c.min == c.max && (c.min == 0.0 || c.min == 1.0);
}

// A column that can split the rows into groups: up to kMaxGroups values, or numbers (cut into groups).
bool Groupable(const ProfiledColumn& c) {
    return c.facts.distinct >= 2 && (c.facts.distinct <= tte::kMaxGroups || Measurable(c));
}

std::string Key(const std::string& dataset, const tte::TimeToEventRequest& r) {
    std::string key = dataset + "|" + r.time + "|" + r.event + "|" + r.group + "|" + std::to_string(r.quantile_groups);
    char buf[32];
    for (const double t : r.survival_times) {
        std::snprintf(buf, sizeof(buf), "|%.17g", t);
        key += buf;
    }
    return key;
}

void Label(const char* text) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text);
    ImGui::SameLine();
}

void Faint(const std::string& text) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(ui::CurrentTokens().text_faint, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void Heading(const char* text) { ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text); }

void NumberCell(const std::string& text, const ImVec4* colour = nullptr) {
    ImGui::TableNextColumn();
    const float w = ImGui::CalcTextSize(text.c_str()).x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - w));
    if (colour) ImGui::TextColored(*colour, "%s", text.c_str());
    else ImGui::TextUnformatted(text.c_str());
}

// A table that never hides a name or a heading: each column as wide as its
// text, scrolling sideways when the panel is narrower than the table, the
// first column (the group) kept in view. `rows` sets its height.
bool BeginTable(const char* id, int columns, int rows) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float height = static_cast<float>(rows) * (ImGui::GetTextLineHeight() + 2.0f * style.CellPadding.y) +
                         style.ScrollbarSize + 2.0f * style.CellPadding.y;
    if (!ImGui::BeginTable(id, columns,
                           ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_ScrollX | ImGuiTableFlags_RowBg |
                               ImGuiTableFlags_NoSavedSettings,
                           ImVec2(0.0f, height)))
        return false;
    ImGui::TableSetupScrollFreeze(1, 0);
    return true;
}

std::string Count(int64_t n) { return explore_view::Number(static_cast<size_t>(std::max<int64_t>(0, n))); }

std::string Share(double s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", s);
    return buf;
}

// The group's colour, a colour swatch before its name.
void Swatch(size_t index) {
    const ImVec4 colour = ui::SeriesColour(ui::CurrentTokens(), index);
    const float h = ImGui::GetTextLineHeight();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, at.y + h * 0.35f), ImVec2(at.x + h * 0.9f, at.y + h * 0.65f),
                                              ui::ToU32(colour));
    ImGui::Dummy(ImVec2(h * 0.9f, h));
    ImGui::SameLine();
}

}  // namespace

void TimeToEventView::Render(const ExploreContext& context) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!defaults_read_) {
        const core::StudioConfig studio = core::EngineConfig::Instance().GetStudio();
        request_.quantile_groups = studio.time_to_event_quantile_groups;
        censor_ticks_ = studio.time_to_event_censor_ticks;
        defaults_read_ = true;
    }
    if (!ExploreProfileReady(context, "Choose a table in the list to see how long rows go until an event.")) return;
    const DatasetProfile& p = *context.profile;
    if (seen_ != context.profile) {
        seen_ = context.profile;
        job_.Reset();
    }
    if (seen_dataset_ != context.dataset) {
        // Another table: its own columns, starting from its Data Input's target.
        seen_dataset_ = context.dataset;
        request_.time.clear();
        request_.event.clear();
        request_.group.clear();
    }
    RenderControls(context, p);
    ImGui::Spacing();
    if (request_.time.empty() || request_.event.empty()) {
        Faint("This table needs a number column with the time and a column of 0 and 1 with the event; pick them.");
        return;
    }
    request_.survival_times.clear();
    for (const double s : times_)
        if (s > 0.0) request_.survival_times.push_back(s);
    const std::string key = Key(context.dataset, request_);
    const std::string dataset = context.dataset;
    const tte::TimeToEventRequest req = request_;
    const explore::MissingTexts texts = context.missing_texts;
    job_.Ask("Time to event: Kaplan-Meier", key,
             [dataset, req, texts](LambdaTask&) { return tte::RunTimeToEvent(dataset, req, RunNow, texts); });
    const tte::TimeToEventAnswer* a = job_.Answer(key);
    if (!a) {
        if (!job_.Error().empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.error, "%s", job_.Error().c_str());
            ImGui::PopTextWrapPos();
        } else {
            Faint("Working out the curves...");
        }
        return;
    }
    RenderSummary(*a);
    ImGui::Spacing();
    RenderPlot(*a);
    RenderAtRisk(*a);
    ImGui::Spacing();
    RenderGroups(*a);
}

void TimeToEventView::RenderControls(const ExploreContext& context, const DatasetProfile& p) {
    std::vector<plot::ColumnSummary> numbers, events, groups;
    for (const auto& c : p.columns) {
        plot::ColumnSummary s;
        s.name = c.facts.name;
        s.numeric = c.numeric;
        s.distinct = c.facts.distinct;
        s.has_stats = true;
        if (Measurable(c)) numbers.push_back(s);
        if (ZeroOne(c)) events.push_back(s);
        if (Groupable(c)) groups.push_back(s);
    }
    // Defaults: the Data Input's time-to-event target, else the first number
    // column and the first column holding both 0 and 1.
    const auto valid = [&](const std::string& name, bool (*want)(const ProfiledColumn&)) {
        const ProfiledColumn* c = p.Find(name);
        return c && want(*c);
    };
    if (!valid(request_.event, ZeroOne)) {
        request_.event.clear();
        if (valid(context.target_event, ZeroOne)) {
            request_.event = context.target_event;
        } else {
            // A column with both 0 and 1 first: an all-0 flag ahead of the
            // event column is not the event. One value only when none has two.
            for (const auto& c : events)
                if (c.distinct == 2) {
                    request_.event = c.name;
                    break;
                }
            if (request_.event.empty() && !events.empty()) request_.event = events.front().name;
        }
    }
    if (!valid(request_.time, Measurable) || request_.time == request_.event) {
        request_.time.clear();
        if (valid(context.target_time, Measurable)) request_.time = context.target_time;
        else
            for (const auto& c : numbers)
                if (c.name != request_.event) {
                    request_.time = c.name;
                    break;
                }
    }
    if (!request_.group.empty() && (!valid(request_.group, Groupable) || request_.group == request_.time || request_.group == request_.event))
        request_.group.clear();

    ui::FlowRow row;
    row.Next(ImGui::CalcTextSize("Time column").x + 230.0f);
    Label("Time column");
    picker_.Pick("##tte_time", request_.time, numbers, true, nullptr, 220.0f);
    row.Next(ImGui::CalcTextSize("Event column").x + 230.0f);
    Label("Event column");
    picker_.Pick("##tte_event", request_.event, events, true, nullptr, 220.0f);
    if (ImGui::IsItemHovered()) ui::Tooltip("A column of 1 (the event happened at that time) and 0 (censored: no event yet when the row's follow-up ended)");
    row.Next(ImGui::CalcTextSize("Compare groups by").x + 230.0f);
    Label("Compare groups by");
    picker_.Pick("##tte_group", request_.group, groups, false, "(none)", 220.0f);
    if (ImGui::IsItemHovered())
        ui::Tooltip("A column with up to 12 values, one curve each; a number column with more values is cut into groups of about equal rows");
    Faint(!context.target_time.empty() && request_.time == context.target_time && request_.event == context.target_event
              ? "Taken from the Data Input's time-to-event target (its Label and Event columns)."
              : "Any column with up to 12 values compares groups; a number column can be cut into quantile groups.");

    ui::FlowRow settings;
    settings.Next(ImGui::CalcTextSize("Number groups").x + 110.0f);
    Label("Number groups");
    ui::NumberField("##tte_quantiles", &request_.quantile_groups, 2, 10, 1, 60.0f,
                    "A number column with more than 12 values is cut into this many groups of about equal rows "
                    "(the default is in Preferences > Studio)");
    settings.Next(ImGui::CalcTextSize("S(t) at").x + 3.0f * 90.0f);
    Label("S(t) at");
    for (size_t i = 0; i < tte::kMaxSurvivalTimes; ++i) {
        if (i) ImGui::SameLine();
        ui::NumberFieldOptions o;
        o.min = 0.0;
        o.format = "%g";
        o.width = 70.0f;
        o.hint = "A time to give each group's share without the event at; 0 picks a quarter, half and three quarters of the longest time";
        char id[24];
        std::snprintf(id, sizeof(id), "##tte_time_%zu", i);
        ui::NumberField(id, &times_[i], o);
    }
    settings.Next(ImGui::CalcTextSize("Tick censored rows").x + 40.0f);
    ImGui::Checkbox("Tick censored rows", &censor_ticks_);
}

void TimeToEventView::RenderSummary(const tte::TimeToEventAnswer& a) {
    const ui::Tokens& t = ui::CurrentTokens();
    const tte::LogRankWords words = tte::DescribeLogRank(a);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
    ImGui::BeginChild("##tte_log_rank", ImVec2(0, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::TextColored(t.text_dim, "LOG-RANK TEST");
    ImGui::TextUnformatted(words.statistic.c_str());
    if (!words.p.empty()) {
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "\xC2\xB7");
        ImGui::SameLine();
        ImGui::TextUnformatted(words.p.c_str());
    }
    if (!words.verdict.empty())
        ImGui::TextColored(a.log_rank.p_value < 0.05 ? t.accent_text : t.text_dim, "%s", words.verdict.c_str());
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::TextColored(t.text_dim, "%s rows \xC2\xB7 %s events \xC2\xB7 %s rows left out (missing time, event or group)",
                       Count(a.used).c_str(), Count(a.events).c_str(), Count(a.left_out).c_str());
    Faint(a.group_note);
}

void TimeToEventView::RenderPlot(const tte::TimeToEventAnswer& a) {
    const ui::Tokens& t = ui::CurrentTokens();
    Heading("Kaplan-Meier: share of rows without the event yet");
    const double right = a.ticks.empty() ? std::max(1.0, a.max_time) : a.ticks.back();
    if (!ImPlot::BeginPlot("##tte_km", ImVec2(-1, 300.0f), ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) return;
    ImPlot::SetupAxes(a.request.time.c_str(), "S(t)");
    ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, right, ImPlotCond_Always);
    ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 1.02, ImPlotCond_Always);
    if (a.ticks.size() >= 2) ImPlot::SetupAxisTicks(ImAxis_X1, a.ticks.data(), static_cast<int>(a.ticks.size()));
    ImPlot::SetupLegend(ImPlotLocation_NorthEast);
    for (size_t g = 0; g < a.groups.size(); ++g) {
        const auto& c = a.groups[g].curve;
        // From (0, 1) along the steps to the last time.
        std::vector<double> xs = {0.0}, ys = {1.0};
        xs.insert(xs.end(), c.times.begin(), c.times.end());
        ys.insert(ys.end(), c.survival.begin(), c.survival.end());
        const ImVec4 colour = ui::SeriesColour(t, g);
        ImPlot::SetNextLineStyle(colour, 2.0f);
        ImPlot::PlotStairs(a.groups[g].name.c_str(), xs.data(), ys.data(), static_cast<int>(xs.size()));
        if (!censor_ticks_) continue;
        // A short upright tick at each time with censored rows.
        ImDrawList* dl = ImPlot::GetPlotDrawList();
        ImPlot::PushPlotClipRect();
        for (size_t i = 0; i < c.times.size(); ++i) {
            if (c.censored[i] == 0) continue;
            const ImVec2 at = ImPlot::PlotToPixels(c.times[i], c.survival[i]);
            dl->AddLine(ImVec2(at.x, at.y - 4.0f), ImVec2(at.x, at.y + 4.0f), ui::ToU32(colour), 1.5f);
        }
        ImPlot::PopPlotClipRect();
    }
    if (ImPlot::IsPlotHovered()) {
        const double x = ImPlot::GetPlotMousePos().x;
        if (x >= 0.0) {
            ImPlot::SetNextLineStyle(ui::WithAlpha(t.text_dim, 0.5f), 1.0f);
            ImPlot::PlotInfLines("##tte_hover", &x, 1);
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(tte::HoverLine(a, x).c_str());
            ImGui::EndTooltip();
        }
    }
    ImPlot::EndPlot();
    if (censor_ticks_) Faint("| censored: rows whose follow-up ended without the event at that time.");
}

void TimeToEventView::RenderAtRisk(const tte::TimeToEventAnswer& a) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (a.ticks.empty()) return;
    ImGui::Spacing();
    Heading("Number at risk");
    if (!BeginTable("##tte_at_risk", static_cast<int>(a.ticks.size()) + 1, static_cast<int>(a.groups.size()) + 1)) return;
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextColored(t.text_dim, "%s", a.request.time.c_str());
    for (const double tick : a.ticks) NumberCell(tte::FormatTime(tick), &t.text_dim);
    for (size_t g = 0; g < a.groups.size(); ++g) {
        ImGui::PushID(a.groups[g].name.c_str());
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        Swatch(g);
        ImGui::TextUnformatted(a.groups[g].name.c_str());
        for (const int64_t n : a.groups[g].at_risk_at_ticks) NumberCell(Count(n));
        ImGui::PopID();
    }
    ImGui::EndTable();
}

void TimeToEventView::RenderGroups(const tte::TimeToEventAnswer& a) {
    const ui::Tokens& t = ui::CurrentTokens();
    const int columns = 5 + static_cast<int>(a.survival_times.size());
    if (!BeginTable("##tte_groups", columns, static_cast<int>(a.groups.size()) + 1)) return;
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    Heading("Group");
    NumberCell("Rows", &t.text_dim);
    NumberCell("Events", &t.text_dim);
    NumberCell("Censored", &t.text_dim);
    NumberCell("Median time to event", &t.text_dim);
    if (ImGui::IsItemHovered()) ui::Tooltip("The first time at which half the group's rows or fewer are without the event; not reached when that never happens");
    for (const double s : a.survival_times) NumberCell("S(" + tte::FormatTime(s) + ")", &t.text_dim);
    for (size_t g = 0; g < a.groups.size(); ++g) {
        const auto& group = a.groups[g];
        ImGui::PushID(group.name.c_str());
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        Swatch(g);
        ImGui::TextUnformatted(group.name.c_str());
        NumberCell(Count(group.curve.rows));
        NumberCell(Count(group.curve.total_events));
        NumberCell(Count(group.curve.rows - group.curve.total_events));
        NumberCell(tte::FormatTime(group.curve.median), std::isnan(group.curve.median) ? &t.text_dim : nullptr);
        for (const double s : group.survival_at_times) NumberCell(Share(s));
        ImGui::PopID();
    }
    ImGui::EndTable();
}

}  // namespace cyxwiz
