#include "studio_debugger_panel.h"
#include "../../core/training_difference.h"
#include "../../core/project_manager.h"
#include "studio_debugger_widgets.h"
#include "../separate_windows.h"

#include <cmath>
#include <cstdio>
#include <charconv>

namespace cyxwiz {
namespace td = training_difference;
using std::to_string;

struct StudioDifferenceView {
    td::Request draft, applied;
    char absolute[48] = "1e-6", relative[48] = "1e-5";
    std::string applied_absolute = absolute, applied_relative = relative;
    bool loading = false, alignment = false;
    std::string error;
    std::shared_ptr<td::Report> report;
    td::Position selected;
    size_t page = 0, window = 0;
    bool reveal = false;
    void Select(td::Position p) {
        selected = p;
        page = p.offset / 64;
        window = p.offset / 32;
        reveal = true;
    }
};

namespace {
using View = StudioDifferenceView;
std::string Number(double value) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return buf;
}
bool Parse(const char* text, double& value) {
    const auto end = text + std::char_traits<char>::length(text);
    auto parsed = std::from_chars(text, end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(value) && value >= 0;
}
void CompareRuns(const std::shared_ptr<View>& view) {
    view->loading = true;
    view->error.clear();
    view->applied = view->draft;
    view->applied_absolute = view->absolute;
    view->applied_relative = view->relative;
    view->report.reset();
    auto report = std::make_shared<td::Report>();
    AsyncTaskManager::Instance().RunAsync("Studio Debugger: compare saved forward outputs",
        [report, q = view->applied](LambdaTask&) { *report = td::Compare(q); }, nullptr,
        [weak = std::weak_ptr<View>(view), report](bool ok, const std::string& why) {
            auto v = weak.lock();
            if (!v) return;
            v->loading = false;
            if (!ok) { v->error = why.empty() ? "Could not read the saved snapshots." : why; return; }
            v->report = report;
            auto start = report->first;
            if (start.row < 0 && !report->rows.empty()) {
                start = {0, 0};
                for (int i = 0; i < static_cast<int>(report->rows.size()); ++i)
                    if (!report->rows[i].gap.empty()) { start.row = i; break; }
            }
            v->Select(start);
        });
}

void Fact(const char* name, const std::string& value, const ImVec4& color) {
    ImGui::TextColored(DebuggerMuted(), "%s", name);
    SameLineIfFits(ImGui::CalcTextSize(value.c_str()).x + 5);
    ImGui::TextColored(color, "%s", value.c_str());
}
std::string Title(const td::Row& r) {
    return r.node < 0 ? r.name : r.name + " #" + to_string(r.node);
}
std::string Shape(const td::Row& r) {
    std::string shape;
    for (auto n : r.shape) shape += (shape.empty() ? "" : " x ") + to_string(n);
    return shape;
}
void Inspector(const View& v, const td::Row& r) {
    const size_t i = v.selected.offset;
    auto error = td::Measure(r.a[i], r.b[i], v.applied);
    bool finite = std::isfinite(r.a[i]) && std::isfinite(r.b[i]);
    ImGui::TextColored(error.outside ? DebuggerWarning() : DebuggerSuccess(), "%s",
        !finite ? "Nonfinite value" : error.outside ? "Outside tolerance" : "Within tolerance");
    ImGui::TextWrapped("Offset %zu   %s", i, td::Coordinate(r.shape, i).c_str());
    if (!r.shape.empty()) {
        size_t slot = r.shape.size() == 4 ? i % r.shape.back() : i / (r.a.size() / r.shape.front());
        ImGui::TextDisabled("Evaluation slot %zu", slot);
        ImGui::SetItemTooltip("Zero-based batch position. Rank-four image captures store the batch last.");
    }
    ImGui::Separator();
    Fact("A", Number(r.a[i]), DebuggerPalette().builtin);
    Fact("B", Number(r.b[i]), DebuggerAccentText());
    Fact("Absolute", finite ? Number(error.absolute) : "Undefined", DebuggerPalette().text);
    Fact("Relative", finite ? Number(error.relative) : "Undefined", DebuggerPalette().text);
    Fact("Allowed", finite ? Number(error.allowed) : "Undefined", DebuggerPalette().text);
    ImGui::SetItemTooltip("Absolute tolerance + relative tolerance multiplied by the magnitude of A.");
    if (r.epoch == v.report->update_epoch) ImGui::TextDisabled("Resume update %d", v.report->update);
    else ImGui::TextDisabled("Epoch only. Update unknown.");
    ImGui::TextWrapped("%s   %s", r.output.c_str(), r.pin < 0 ? "Pin unknown" : ("Pin " + to_string(r.pin)).c_str());
}
void TensorDialog(View& v, const td::Row& r) {
    const auto* viewport = ImGui::GetWindowViewport();
    ::gui::NextWindowFollowsCurrent();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {.5f, .5f});
    const float height = viewport->Size.x < 700.f ? 704.f : 598.f;
    ImGui::SetNextWindowSize({std::min(740.f, viewport->Size.x * .93f), std::min(height, viewport->Size.y * .9f)}, ImGuiCond_Appearing);
    bool open = true;
    if (!ImGui::BeginPopupModal("Recorded tensor", &open)) return;
    ImGui::TextWrapped("Epoch %d   %s   Call %zu   %s", r.epoch, Title(r).c_str(), r.call, Shape(r).c_str());
    const size_t previous_page = v.page;
    if (ui::SecondaryButton("Previous page", v.page > 0)) --v.page;
    SameLineIfFits(115);
    if (ui::SecondaryButton("Next page", (v.page + 1) * 64 < r.a.size())) ++v.page;
    SameLineIfFits(150);
    const bool show = ui::LinkButton("Show selection") || ImGui::IsWindowAppearing();
    if (show) v.page = v.selected.offset / 64;
    ImGui::TextWrapped("Page %zu of %zu    Absolute error (rounded)", v.page + 1, (r.a.size() + 63) / 64);
    // Bound the grid so narrow windows keep the exact measurements and return control visible.
    const float grid_height = std::clamp(ImGui::GetContentRegionAvail().y - 255.f, 96.f, 288.f);
    const int columns = std::clamp(int((ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ScrollbarSize) / 79.f), 1, 8);
    if (ImGui::BeginTable("##cells", columns, ImGuiTableFlags_ScrollY, {0, grid_height})) {
        for (size_t i = v.page * 64; i < std::min(r.a.size(), v.page * 64 + 64); ++i) {
            ImGui::TableNextColumn();
            auto d = td::Measure(r.a[i], r.b[i], v.applied);
            char label[32];
            std::snprintf(label, sizeof(label), "%.3g", d.absolute);
            ImGui::PushID(static_cast<int>(i));
            ImGui::PushStyleColor(ImGuiCol_Button, i == v.selected.offset ? DebuggerAccent() :
                DebuggerWithAlpha(d.outside ? DebuggerDanger() : DebuggerSuccess(), .22f));
            if (ImGui::Button(label, {-1, 0})) v.Select({v.selected.row, i});
            if (show && i == v.selected.offset) ImGui::SetScrollHereY(.5f);
            if (!show && previous_page != v.page && i == v.page * 64) ImGui::SetScrollHereY(0.f);
            ImGui::PopStyleColor();
            ImGui::SetItemTooltip("Offset %zu\nA %.17g\nB %.17g\nError %.17g", i, r.a[i], r.b[i], d.absolute);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    Inspector(v, r);
    if (ui::PrimaryButton("Return to comparison")) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void Plot(View& v, const td::Row& r) {
    if (ui::SecondaryButton("< 32", v.window > 0)) --v.window;
    ImGui::SameLine();
    if (ui::SecondaryButton("32 >", (v.window + 1) * 32 < r.a.size())) ++v.window;
    size_t start = v.window * 32, end = std::min(r.a.size(), start + 32);
    SameLineIfFits(130);
    ImGui::TextDisabled("%zu - %zu of %zu", start, end - 1, r.a.size());
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    ImGui::InvisibleButton("##forward", {width, 110});
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, {origin.x + width, origin.y + 110}, DebuggerU32(DebuggerInputBg()), 5);
    const float step = width / float(end - start);
    double lo = INFINITY, hi = -INFINITY;
    for (size_t i = start; i < end; ++i) for (double d : {r.a[i], r.b[i]})
        if (std::isfinite(d)) { lo = std::min(lo, d); hi = std::max(hi, d); }
    if (ImGui::IsItemHovered()) {
        auto i = start + std::clamp(int((ImGui::GetMousePos().x - origin.x) / step), 0, int(end - start) - 1);
        ImGui::SetItemTooltip("Select offset %zu\nA %.9g\nB %.9g", i, r.a[i], r.b[i]);
        if (ImGui::IsItemClicked()) v.Select({v.selected.row, i});
    }
    for (size_t i = start; i < end; ++i) {
        float x = origin.x + step * (float(i - start) + .5f);
        if (td::Measure(r.a[i], r.b[i], v.applied).outside)
            draw->AddRectFilled({x - step/2, origin.y}, {x + step/2, origin.y + 110}, DebuggerU32(DebuggerDanger(), .2f));
        if (i == v.selected.offset) draw->AddLine({x, origin.y}, {x, origin.y + 110}, DebuggerU32(DebuggerMuted()));
        auto trace = [&](const auto& data, ImVec4 color) {
            auto y = [&](double d) { return origin.y + (hi > lo ? 101.f - 92.f * float(std::isfinite(hi-lo) ? (d-lo)/(hi-lo) : (d*.5-lo*.5)/(hi*.5-lo*.5)) : 55.f); };
            if (!std::isfinite(data[i])) return;
            if (i > start && std::isfinite(data[i-1]))
                draw->AddLine({x-step, y(data[i-1])}, {x,y(data[i])}, DebuggerU32(color), 1.7f);
            if (i == v.selected.offset || end == start + 1) draw->AddCircleFilled({x,y(data[i])}, 3.f, DebuggerU32(color));
        };
        trace(r.a, DebuggerPalette().builtin); trace(r.b, DebuggerAccentText());
    }
    ImGui::TextColored(DebuggerPalette().builtin, "A  Reference");
    SameLineIfFits(115);
    ImGui::TextColored(DebuggerAccentText(), "B  Candidate");
}

void Details(View& v, const td::Row& r) {
    ImGui::TextWrapped("%s   Call %zu", Title(r).c_str(), r.call);
    ImGui::TextWrapped("Epoch %d    %s    %s", r.epoch, r.output.c_str(), Shape(r).c_str());
    const auto prev = v.report->Next(v.selected, true), next = v.report->Next(v.selected, false);
    if (ui::SecondaryButton("Previous difference", prev.row >= 0)) v.Select(prev);
    SameLineIfFits(160);
    if (ui::SecondaryButton("Next difference", next.row >= 0)) v.Select(next);
    if (&r != &v.report->rows[v.selected.row]) return;
    if (!r.gap.empty()) { ImGui::TextWrapped("%s. No values compared.", r.gap.c_str()); return; }
    Plot(v, r);
    if (r.hits.empty()) { ImGui::TextDisabled("No differences in this output."); return; }
    bool narrow = ImGui::GetContentRegionAvail().x < 440;
    ImGui::TextDisabled("%zu outside tolerance", r.hits.size());
    if (ImGui::BeginTable("##hits", narrow ? 2 : 5, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg,
                          {0, std::min(196.f, ImGui::GetTextLineHeightWithSpacing() * float(r.hits.size() + 2))})) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Offset", ImGuiTableColumnFlags_WidthFixed, 62);
        ImGui::TableSetupColumn("Coordinate", ImGuiTableColumnFlags_WidthStretch, 1.5f);
        if (!narrow) for (auto label : {"A", "B", "Abs error"}) ImGui::TableSetupColumn(label);
        ImGui::TableHeadersRow();
        ImGuiListClipper clip;
        clip.Begin(static_cast<int>(r.hits.size()));
        while (clip.Step()) for (int j = clip.DisplayStart; j < clip.DisplayEnd; ++j) {
            size_t i = r.hits[j];
            ImGui::TableNextColumn();
            if (ImGui::Selectable(to_string(i).c_str(), i == v.selected.offset, ImGuiSelectableFlags_SpanAllColumns))
                v.Select({v.selected.row, i});
            ImGui::SetItemTooltip("A %.17g\nB %.17g", r.a[i], r.b[i]);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(td::Coordinate(r.shape, i).c_str());
            if (!narrow) for (double value : {r.a[i], r.b[i], std::abs(r.a[i]-r.b[i])}) {
                ImGui::TableNextColumn(); ImGui::Text("%.5g", value);
            }
        }
        ImGui::EndTable();
    }
}
void Body(View& v) {
    auto& report = *v.report;
    if (report.blocked) ImGui::TextColored(DebuggerDanger(), "Comparison blocked");
    else {
        if (report.hits) {
            const auto& first = report.rows[report.first.row];
            ImGui::TextColored(DebuggerWarning(), "First observed difference");
            SameLineIfFits(230);
            ImGui::TextWrapped("Epoch %d    %s    Offset %zu", first.epoch, Title(first).c_str(), report.first.offset);
        } else ImGui::TextWrapped("%s", report.uncertain || report.gaps ? "No difference in available values" : "Recorded outputs within tolerance");
        ImGui::TextWrapped("%zu outside tolerance of %zu values    %zu gaps", report.hits, report.values, report.gaps);
        if (report.uncertain || report.gaps)
            ImGui::TextWrapped("Partial evidence. Missing values or unverified alignment can hide an earlier difference.");
        if (ui::PrimaryButton("First difference", report.hits != 0)) v.Select(report.first);
        SameLineIfFits(145);
        if (ui::SecondaryButton(v.alignment ? "Hide alignment" : "Alignment")) v.alignment = !v.alignment;
        ImGui::SetItemTooltip("Review graph, inputs, seeds, provider use and checkpoint evidence.");
    }
    if (report.blocked || v.alignment) {
        for (const auto& c : report.checks) {
            const bool pass = c.status == td::Status::Match, block = c.status == td::Status::Block;
            ImGui::Separator();
            ImGui::TextColored(pass ? DebuggerSuccess() : block ? DebuggerDanger() : DebuggerWarning(),
                               "%s    %s", pass ? "Match" : block ? "Blocked" : "Unknown", c.label.c_str());
            ImGui::TextWrapped("%s", c.detail.c_str());
        }
    }
    if (report.blocked || v.selected.row < 0) return;
    ImGui::Separator();
    for (int i = 0; i < int(report.rows.size());) {
        const int epoch = report.rows[i].epoch;
        size_t hits = 0, gaps = 0;
        int start = i, target = -1;
        while (i < int(report.rows.size()) && report.rows[i].epoch == epoch) {
            auto& r = report.rows[i];
            if (target < 0 && (!r.hits.empty() || !r.gap.empty())) target = i;
            hits += r.hits.size(); gaps += !r.gap.empty();
            ++i;
        }
        if (target < 0) target = start;
        auto label = "Epoch " + to_string(epoch) + "   " + to_string(hits) + (gaps ? "   gap" : "");
        if (start) SameLineIfFits(ImGui::CalcTextSize(label.c_str()).x + 30);
        bool active = report.rows[v.selected.row].epoch == epoch;
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, DebuggerWithAlpha(DebuggerAccent(), .42f));
        if (ImGui::Button(label.c_str())) {
            auto& h = report.rows[target].hits;
            v.Select({target, h.empty() ? 0u : h.front()});
        }
        if (active) ImGui::PopStyleColor();
        ImGui::SetItemTooltip("%zu differences and %zu gaps in epoch %d.", hits, gaps, epoch);
    }
    const float width = ImGui::GetContentRegionAvail().x;
    bool wide = width >= 944, split = width >= 780;
    if (split && !ImGui::BeginTable("##compare_layout", wide ? 3 : 2, ImGuiTableFlags_BordersInnerV)) return;
    if (split) {
        if (wide) ImGui::TableSetupColumn("Order", ImGuiTableColumnFlags_WidthFixed, 204);
        ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Inspector", ImGuiTableColumnFlags_WidthFixed, 268);
        ImGui::TableNextColumn();
    }
    CardHeading("Forward calls");
    const int current = report.rows[v.selected.row].epoch;
    if (ImGui::BeginChild("##order", {0, wide ? 330.f : 130.f}, ImGuiChildFlags_Borders)) {
        for (int i = 0; i < int(report.rows.size()); ++i) {
            auto& r = report.rows[i];
            if (r.epoch != current) continue;
            ImGui::PushID(i);
            if (ImGui::Selectable(Title(r).c_str(), i == v.selected.row, 0, {0, ImGui::GetTextLineHeightWithSpacing()}))
                v.Select({i, r.hits.empty() ? 0u : r.hits.front()});
            if (i == v.selected.row && v.reveal) { ImGui::SetScrollHereY(.5f); v.reveal = false; }
            ImGui::SetItemTooltip("%s\nCall %zu   %s\n%s", Title(r).c_str(), r.call, r.output.c_str(), Shape(r).c_str());
            if (!r.gap.empty()) ImGui::TextColored(DebuggerWarning(), "%s", r.gap.c_str());
            else ImGui::TextColored(r.hits.empty() ? DebuggerMuted() : DebuggerWarning(), "Call %zu    %zu / %zu", r.call, r.hits.size(), r.a.size());
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    if (wide) ImGui::TableNextColumn();
    Details(v, report.rows[v.selected.row]);
    if (split) ImGui::TableNextColumn();
    const auto& r = report.rows[v.selected.row];
    if (r.gap.empty()) {
        CardHeading("Recorded value");
        Inspector(v, r);
        if (ui::SecondaryButton("Inspect tensor")) {
            v.page = v.selected.offset / 64;
            ImGui::OpenPopup("Recorded tensor");
        }
        ImGui::SetItemTooltip("Browse 64 values at a time without changing the selected offset.");
        TensorDialog(v, r);
    }
    if (split) ImGui::EndTable();
}
}  // namespace

void StudioDebuggerPanel::RenderNumericalDifferences() {
    if (!ImGui::BeginChild("##run_difference")) { ImGui::EndChild(); return; }
    if (!differences_) {
        differences_ = std::make_shared<View>();
        differences_->draft.a = shown_training_run_;
        differences_->draft.project = ProjectManager::Instance().GetProjectRoot();
        if (!history_loaded_ && !history_refresh_in_progress_) RequestRunHistoryRefresh();
    }
    auto& v = *differences_;
    auto& q = v.draft;
    CardHeading("Saved evaluation outputs");
    ImGui::TextWrapped("Forward calls in A order. Only recorded epochs are compared.");
    if (q.b.empty()) for (auto& r : training_run_rows_) if (r.run_id != q.a) { q.b = r.run_id; break; }
    ImGui::BeginDisabled(v.loading);
    const float width = ImGui::GetContentRegionAvail().x;
    auto run = [&](const char* label, std::string& id, const std::string& other) {
        ImGui::TextUnformatted(label + 2);
        SameLineIfFits(185);
        ImGui::SetNextItemWidth(std::min(265.f, ImGui::GetContentRegionAvail().x));
        if (ImGui::BeginCombo(label, id.empty() ? "Select run" : id.c_str(), ImGuiComboFlags_None)) {
            for (const auto& item : training_run_rows_) {
                if (item.run_id == other) continue;
                const auto name = item.run_id + "   " + item.when;
                if (ImGui::Selectable(name.c_str(), id == item.run_id)) { id = item.run_id; q.epoch = 0; }
                ImGui::SetItemTooltip("%s\n%s", item.title.c_str(), item.detail.c_str());
            }
            ImGui::EndCombo();
        }
    };
    run("##A", q.a, q.b);
    if (width > 700) ImGui::SameLine();
    if (ui::SecondaryButton("Swap", !q.b.empty())) std::swap(q.a, q.b);
    ImGui::SetItemTooltip("Make B the reference for relative tolerance.");
    if (width > 700) ImGui::SameLine();
    run("##B", q.b, q.a);
    bool samePair = q.a == v.applied.a && q.b == v.applied.b;
    if (v.report && samePair && !v.report->epochs.empty()) {
        ImGui::SetNextItemWidth(140);
        if (ImGui::BeginCombo("##range", q.epoch ? ("Epoch " + to_string(q.epoch)).c_str() : "All epochs")) {
            if (ImGui::Selectable("All epochs", !q.epoch)) q.epoch = 0;
            for (int e : v.report->epochs)
                if (ImGui::Selectable(("Epoch " + to_string(e)).c_str(), q.epoch == e)) q.epoch = e;
            ImGui::EndCombo();
        }
        SameLineIfFits(200);
    }
    auto tolerance = [](const char* label, char (&buffer)[48]) {
        ImGui::TextUnformatted(label);
        SameLineIfFits(100);
        ImGui::SetNextItemWidth(104);
        ImGui::PushID(label);
        ImGui::InputText("##value", buffer, sizeof(buffer), ImGuiInputTextFlags_CharsScientific);
        ImGui::SetItemTooltip("%s: %s\nFlag when |B - A| > absolute + relative x |A|.\nNonfinite observations always fail.", label, buffer);
        ImGui::PopID();
    };
    tolerance("Absolute", v.absolute);
    SameLineIfFits(200);
    tolerance("Relative", v.relative);
    bool valid = Parse(v.absolute, q.absolute) && Parse(v.relative, q.relative);
    const bool edited = !valid || v.applied.absolute != q.absolute || v.applied.relative != q.relative;
    SameLineIfFits(105);
    if (ui::PrimaryButton("Compare", valid && !q.b.empty() && q.a != q.b)) CompareRuns(differences_);
    if (edited) {
        SameLineIfFits(130);
        if (ui::SecondaryButton("Discard edits")) {
            q.absolute = v.applied.absolute; q.relative = v.applied.relative;
            std::snprintf(v.absolute, sizeof(v.absolute), "%s", v.applied_absolute.c_str());
            std::snprintf(v.relative, sizeof(v.relative), "%s", v.applied_relative.c_str());
            if (!q.b.empty()) CompareRuns(differences_);
        }
    } else if (v.report && samePair && q.epoch != v.applied.epoch && !v.loading) CompareRuns(differences_);
    ImGui::EndDisabled();
    ImGui::Separator();
    if (v.loading) ImGui::TextDisabled("Checking alignment and reading recorded outputs...");
    else if (!valid) ImGui::TextWrapped("Enter finite, nonnegative tolerances.");
    else if (!v.error.empty()) ImGui::TextWrapped("%s", v.error.c_str());
    else if (q.b.empty()) ImGui::TextWrapped("Save a second training run with layer captures, then refresh Runs.");
    else if (edited || !samePair || !v.report) ImGui::TextWrapped("Choose Compare to apply this selection.");
    else Body(v);
    ImGui::EndChild();
}
}  // namespace cyxwiz
