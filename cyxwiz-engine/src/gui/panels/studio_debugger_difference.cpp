#include "studio_debugger_panel.h"
#include "studio_debugger_update.h"
#include "studio_debugger_difference_inspector.h"
#include "../../core/training_difference.h"
#include "../../core/backward_history.h"
#include "../../core/studio_live_debug.h"
#include "../../core/project_manager.h"
#include "studio_debugger_widgets.h"
#include "../separate_windows.h"
#include "../ui_widgets.h"

#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace cyxwiz {
namespace td = training_difference;
using std::to_string;

struct StudioDifferenceView {
    td::Request draft, applied;
    int mode = 0;
    // Keep the cursor, not a second copy of all paired tensors.
    struct Cursor {
        td::Request request;
        td::Position position;
        size_t window = 0, module = 0, call = 0;
        int epoch = 0, node = -1, pin = -1;
        std::string tensor;
        std::vector<size_t> shape;
        bool alignment = false;
    } cursors[3];
    bool History() const { return applied.kind == td::Kind::History; }
    bool Gradients() const { return applied.kind == td::Kind::Gradients; }
    char absolute[48] = "1e-6", relative[48] = "1e-5";
    std::string applied_absolute = absolute, applied_relative = relative;
    bool loading = false, alignment = false;
    std::string error;
    std::shared_ptr<td::Report> report;
    td::Position selected;
    size_t page = 0, window = 0;
    bool reveal = false;
    float pin_order_width = 0.f;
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
    // strtod, not from_chars: Apple's libc++ only has floating from_chars from macOS 26.
    // It also takes leading spaces, '+' and hex, which from_chars refuses.
    if (!*text || std::isspace(static_cast<unsigned char>(*text)) || *text == '+' || std::strpbrk(text, "xX"))
        return false;
    char* end = nullptr;
    value = std::strtod(text, &end);
    return *end == '\0' && std::isfinite(value) && value >= 0;
}
void CompareRuns(const std::shared_ptr<View>& view) {
    if (view->report && view->selected.row >= 0) {
        auto& c = view->cursors[static_cast<int>(view->applied.kind)];
        const auto& r = view->report->rows[view->selected.row];
        c = {view->applied, view->selected, view->window, r.module, r.call, r.epoch, r.node, r.pin,
             r.output, r.shape, view->alignment};
    }
    view->selected = {};
    view->alignment = false;
    view->loading = true;
    view->error.clear();
    view->applied = view->draft;
    view->applied_absolute = view->absolute;
    view->applied_relative = view->relative;
    view->report.reset();
    auto report = std::make_shared<td::Report>();
    AsyncTaskManager::Instance().RunAsync("Studio Debugger: compare saved tensors",
        [report, q = view->applied](LambdaTask&) { *report = td::Compare(q); }, nullptr,
        [weak = std::weak_ptr<View>(view), report](bool ok, const std::string& why) {
            auto v = weak.lock();
            if (!v) return;
            v->loading = false;
            if (!ok) { v->error = why.empty() ? "Could not read the saved snapshots." : why; return; }
            v->report = report;
            const auto& c = v->cursors[static_cast<int>(v->applied.kind)];
            const auto& old = c.request;
            const auto& now = v->applied;
            if (c.position.row >= 0 && c.position.row < int(report->rows.size()) &&
                old.a == now.a && old.b == now.b && old.epoch == now.epoch &&
                old.absolute == now.absolute && old.relative == now.relative) {
                const auto& r = report->rows[c.position.row];
                if (r.epoch == c.epoch && r.node == c.node && r.module == c.module && r.call == c.call &&
                    r.pin == c.pin && r.output == c.tensor && r.shape == c.shape &&
                    ((!r.gap.empty() && !c.position.offset) || (c.position.offset < r.a.size() && c.window * 32 < r.a.size()))) {
                    v->Select(c.position);
                    v->window = c.window;
                    v->alignment = c.alignment;
                    return;
                }
            }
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
    if (!v.Gradients() && !v.History() && !r.shape.empty()) {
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
    if (v.History()) ImGui::TextDisabled("Before update %d", v.report->history->update + 1);
    else if (r.epoch == v.report->update_epoch) ImGui::TextDisabled("Resume update %d", v.report->update);
    else ImGui::TextDisabled("Epoch only. Update unknown.");
    if (v.Gradients()) ImGui::TextWrapped("Parameter   %s", r.output.c_str());
    else ImGui::TextWrapped("%s   %s", r.output.c_str(), r.pin < 0 ? "Pin unknown" : ("Pin " + to_string(r.pin)).c_str());
}
void TensorDialog(View& v, const td::Row& r) {
    const auto* viewport = ImGui::GetWindowViewport();
    ::gui::NextWindowFollowsCurrent();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {.5f, .5f});
    const float height = viewport->Size.x < 700.f ? 704.f : 598.f;
    ImGui::SetNextWindowSize({std::min(740.f, viewport->Size.x * .93f), std::min(height, viewport->Size.y * .9f)}, ImGuiCond_Appearing);
    bool open = true;
    if (!ImGui::BeginPopupModal("Recorded tensor", &open)) return;
    if (v.Gradients()) ImGui::TextWrapped("Epoch %d   %s   %s   %s", r.epoch, Title(r).c_str(), r.output.c_str(), Shape(r).c_str());
    else ImGui::TextWrapped("Epoch %d   %s   Call %zu   %s", r.epoch, Title(r).c_str(), r.call, Shape(r).c_str());
    if (v.History() && r.partial)
        ImGui::TextWrapped("%s    Retained %zu of %zu values", r.output.c_str(), r.a.size(),
                           v.report->history->events[v.selected.row].count);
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
    ImGui::InvisibleButton("##values", {width, 110});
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
    if (std::isfinite(lo) && std::isfinite(hi))
        ImGui::TextDisabled("Vertical range   %.5g to %.5g", lo, hi);
    ImGui::TextColored(DebuggerPalette().builtin, "A  Reference");
    SameLineIfFits(115);
    ImGui::TextColored(DebuggerAccentText(), "B  Candidate");
}

std::string Count(size_t count, const char* noun) {
    return to_string(count) + " " + noun + (count == 1 ? "" : "s");
}

void SelectRow(View& v, int index) {
    const auto& row = v.report->rows[index];
    v.Select({index, row.hits.empty() ? 0u : row.hits.front()});
}

void GradientModules(View& v, bool wide) {
    const auto& report = *v.report;
    const int epoch = report.rows[v.selected.row].epoch;
    size_t paired = 0, total = 0;
    for (const auto& m : report.modules) if (report.rows[m.begin].epoch == epoch) {
        paired += m.paired;
        total += m.end - m.begin;
    }
    CardHeading("Modules with gradients");
    ImGui::TextDisabled("%zu of %zu paired", paired, total);
    ImGui::SetItemTooltip("Named parameter tensors at epoch %d. Layers without parameters have no gradient rows.", epoch);
    if (ImGui::BeginChild("##gradient_modules", {0, wide ? 265.f : 125.f}, ImGuiChildFlags_Borders)) {
        for (const auto& m : report.modules) {
            const auto& r = report.rows[m.begin];
            if (r.epoch != epoch) continue;
            ImGui::PushID(m.begin);
            const bool active = v.selected.row >= m.begin && v.selected.row < m.end;
            if (ImGui::Selectable(Title(r).c_str(), active)) SelectRow(v, m.target);
            ImGui::SetItemTooltip("%s\nModule %zu   %zu values outside tolerance", Title(r).c_str(), r.module, m.hits);
            if (active && v.reveal) { ImGui::SetScrollHereY(.5f); v.reveal = false; }
            const size_t size = m.end - m.begin;
            ImGui::TextColored(m.hits || size != m.paired ? DebuggerWarning() : DebuggerMuted(),
                               "%zu of %zu paired", m.paired, size);
            if (m.hits || size != m.paired) {
                SameLineIfFits(52);
                if (m.hits) ImGui::TextColored(DebuggerWarning(), "%zu out", m.hits);
                else ImGui::TextColored(DebuggerWarning(), "Gap");
            }
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
}

void ParameterPicker(View& v) {
    const auto& report = *v.report;
    const auto& r = report.rows[v.selected.row];
    if (r.node < 0) return;
    const auto group = std::lower_bound(report.modules.begin(), report.modules.end(), v.selected.row,
        [](const td::ModuleGroup& m, int index) { return m.end <= index; });
    if (group == report.modules.end() || v.selected.row < group->begin) return;
    ImGui::TextWrapped("%s   Module %zu", Title(r).c_str(), r.module);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##parameter", r.output.c_str())) {
        for (int i = group->begin; i < group->end; ++i) {
            const auto& item = report.rows[i];
            const auto label = item.output + "    " + Shape(item) + "    " +
                (item.gap.empty() ? Count(item.hits.size(), "difference") : item.gap);
            ImGui::PushID(i);
            if (ImGui::Selectable(label.c_str(), i == v.selected.row)) SelectRow(v, i);
            ImGui::SetItemTooltip("%s", label.c_str());
            if (i == v.selected.row) ImGui::SetItemDefaultFocus();
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Select a named parameter gradient from this module. Each tensor is measured once after backward.");
}

const char* ParameterMeaning(const std::string& key) {
    const auto name = key.substr(key.find_last_of('.') + 1);
    if (name == "W_q") return "Query projection weights";
    if (name == "W_k") return "Key projection weights";
    if (name == "W_v") return "Value projection weights";
    if (name == "W_o") return "Output projection weights";
    if (name == "bias") return "Bias";
    if (name == "weight" || name == "weights") return "Weights";
    if (name.ends_with("_W_hh")) return "Recurrent weights";
    if (name.ends_with("_W_ih")) return "Input weights";
    return "Parameter gradient";
}

void Details(View& v, const td::Row& r) {
    if (v.Gradients()) {
        if (r.node >= 0) {
            ImGui::TextWrapped("Epoch %d    %s    %s", r.epoch, ParameterMeaning(r.output), Shape(r).c_str());
            if (r.gap.empty()) ImGui::TextDisabled("%zu of %zu outside tolerance", r.hits.size(), r.a.size());
        } else ImGui::TextWrapped("Epoch %d    %s", r.epoch, r.name.c_str());
    } else if (!v.History()) {
        ImGui::TextWrapped("%s   Call %zu", Title(r).c_str(), r.call);
        ImGui::TextWrapped("Epoch %d    %s    %s", r.epoch, r.output.c_str(), Shape(r).c_str());
    }
    const auto prev = v.report->Next(v.selected, true), next = v.report->Next(v.selected, false);
    if (ui::SecondaryButton("Previous difference", prev.row >= 0)) v.Select(prev);
    SameLineIfFits(160);
    if (ui::SecondaryButton("Next difference", next.row >= 0)) v.Select(next);
    if (&r != &v.report->rows[v.selected.row]) return;
    if (!r.gap.empty()) { ImGui::TextWrapped("%s. No values compared.", r.gap.c_str()); return; }
    Plot(v, r);
    if (r.hits.empty()) { ImGui::TextDisabled("%s", r.partial ? "Retained values match." : "No differences in this tensor."); return; }
    bool narrow = ImGui::GetContentRegionAvail().x < 440;
    if (!v.Gradients()) ImGui::TextDisabled("%zu outside tolerance", r.hits.size());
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
void HistoryBody(View& v) {
    auto& report = *v.report;
    if (!report.history) {
        for (const auto& c : report.checks) if (c.status == td::Status::Block)
            ImGui::TextWrapped("%s    %s", c.label.c_str(), c.detail.c_str());
        return;
    }
    const auto& pass = *report.history;
    const int count = static_cast<int>(pass.events.size());
    if (!count || v.selected.row < 0) { ImGui::TextWrapped("No pin observations in this pass."); return; }
    ImGui::TextWrapped("Epoch %d    Batch %d    %d updates completed    Accumulation %d of %d",
        pass.epoch, pass.batch, pass.update, pass.accumulation + 1, pass.window);
    if (report.observed_only) {
        if (!v.applied.b.empty()) ImGui::TextWrapped("B has no history for this epoch. Inspecting A only.");
    } else {
        if (report.reordered) ImGui::TextColored(DebuggerWarning(), "Order differs. Paired by pin and call.");
        if (report.hits) {
            const auto& first = report.rows[report.first.row];
            if (ui::PrimaryButton("First difference")) v.Select(report.first);
            SameLineIfFits(260);
            ImGui::TextWrapped("First observed in A    #%d    %s    %s [%zu]", report.first.row + 1,
                first.name.c_str(), first.output.c_str(), report.first.offset);
        } else ImGui::TextWrapped("%s", !report.values ? "No paired values" :
            report.partial || report.gaps || report.uncertain ? "No difference in retained values" : "All recorded values match within tolerance");
    }
    if (pass.truncated || report.uncertain)
        ImGui::TextWrapped("Evidence incomplete. Check alignment and capture limits.");
    if (ImGui::TreeNode("Run alignment and capture")) {
        ImGui::TextWrapped("Ordered rows    %zu    Observations    %d", pass.rows.size(), count);
        for (size_t i = 0; i < pass.weights.size(); ++i)
            ImGui::Text("Loss %zu    weight %.7g", i + 1, pass.weights[i]);
        for (const auto& c : report.checks) {
            ImGui::Separator();
            if (report.observed_only) ImGui::TextDisabled("%s", c.label.c_str());
            else {
                const bool matched = c.status == td::Status::Match;
                ImGui::TextColored(matched ? DebuggerSuccess() : DebuggerWarning(),
                                   "%s    %s", matched ? "Match" : "Unknown", c.label.c_str());
            }
            ImGui::TextWrapped("%s", c.detail.c_str());
        }
        ImGui::TreePop();
    }
    const auto jump = [&](int target) {
        if (target < 0 || target >= count) return;
        const auto j = backward_history::MapIndex(pass, v.selected.row, target, v.selected.offset);
        v.Select({target, j && *j < report.rows[target].a.size() ? *j : 0});
    };
    if (report.gaps || report.partial) {
        std::vector<int> gaps;
        for (int i = 0; i < count; ++i)
            if (!report.rows[i].gap.empty() || report.rows[i].partial) gaps.push_back(i);
        auto it = std::lower_bound(gaps.begin(), gaps.end(), v.selected.row);
        int rank = it != gaps.end() && *it == v.selected.row ? int(it - gaps.begin()) + 1 : 0;
        const int previous = it == gaps.begin() ? gaps.back() : *std::prev(it);
        if (rank) ++it;
        const int next = it == gaps.end() ? gaps.front() : *it;
        ImGui::TextColored(DebuggerWarning(), "%zu missing    %zu partial", report.gaps, report.partial);
        SameLineIfFits(264);
        if (ui::SecondaryButton("Previous gap", previous != v.selected.row)) jump(previous);
        SameLineIfFits(62);
        ImGui::TextDisabled("%s / %zu", rank ? to_string(rank).c_str() : "-", gaps.size());
        SameLineIfFits(100);
        if (ui::SecondaryButton("Next gap", next != v.selected.row)) jump(next);
    }
    ImGui::Separator();
    const bool wide = ImGui::GetContentRegionAvail().x >= 960;
    if (wide) {
        if (!ImGui::BeginTable("##history", 3, ImGuiTableFlags_BordersInnerV)) return;
        ImGui::TableSetupColumn("Order", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableSetupColumn("Flow", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthStretch, 1.15f);
        ImGui::TableNextColumn();
    }
    CardHeading("Backward order");
    ImGui::SetItemTooltip("Order of host observations during training, not GPU kernel completion times.");
    if (ui::SecondaryButton("Previous event", v.selected.row > 0)) jump(v.selected.row - 1);
    SameLineIfFits(118);
    if (ui::SecondaryButton("Next event", v.selected.row + 1 < count)) jump(v.selected.row + 1);
    if (ImGui::BeginChild("##pin_order", {0, wide ? 344.f : 145.f}, ImGuiChildFlags_Borders)) {
        // Re-center after a dock change, but let users scroll freely between resizes.
        const float width = ImGui::GetWindowWidth();
        if (ImGui::IsWindowAppearing() || width != v.pin_order_width) v.reveal = true;
        v.pin_order_width = width;
        for (int i = 0; i < count; ++i) {
            const auto& r = report.rows[i];
            const auto& e = pass.events[i];
            ImGui::PushID(i);
            const std::string number = "#" + to_string(i+1) + (report.reordered && r.other_order ? "/" + to_string(r.other_order) : "");
            auto label = number + "   " + r.output + "   " + r.name;
            if (ImGui::Selectable(label.c_str(), v.selected.row == i)) jump(i);
            ImGui::SetItemTooltip("%s\nA #%d   B %s\nPin %d   Call %zu\n%s", r.name.c_str(), i+1,
                r.other_order ? to_string(r.other_order).c_str() : "unavailable", r.pin, r.call, e.note.c_str());
            if (v.reveal && i == v.selected.row) { ImGui::SetScrollHereY(.45f); v.reveal = false; }
            if (!r.gap.empty()) ImGui::TextColored(DebuggerWarning(), "Missing");
            else {
                if (!r.hits.empty()) ImGui::TextColored(DebuggerDanger(), "%zu different", r.hits.size());
                if (r.partial) {
                    if (!r.hits.empty()) SameLineIfFits(88);
                    ImGui::TextColored(DebuggerWarning(), "Partial");
                }
                if (!e.note.empty()) ImGui::TextWrapped("%s", e.note.c_str());
            }
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    if (wide) ImGui::TableNextColumn();
    const int current = v.selected.row;
    const auto& chosen = pass.events[current];
    const auto& row = report.rows[current];
    CardHeading("Gradient flow");
    ImGui::TextWrapped("%s    Call %d    A #%d", Title(row).c_str(), chosen.call, current+1);
    ImGui::TextWrapped("OUT receives dL/dY. IN returns dL/dX before addition.");
    if (chosen.pin >= 0)
        ImGui::TextWrapped("%s %d    Slot %d", chosen.input ? "IN" : "OUT", chosen.pin, chosen.slot + 1);
    else ImGui::TextDisabled("No verified pin");
    if (chosen.input && chosen.source >= 0)
        ImGui::TextWrapped("Upstream node #%d    OUT %d", chosen.source, chosen.output);
    const auto link = [&](int i, const std::string& description) {
        const auto& item = report.rows[i];
        const auto j = backward_history::MapIndex(pass, current, i, v.selected.offset);
        const bool valid = j && *j < item.a.size();
        ImGui::PushID(i);
        std::string text = "#" + to_string(i+1) + "   " + description + "   " + item.output;
        if (ImGui::Selectable(text.c_str(), current == i)) jump(i);
        ImGui::SetItemTooltip("%s\n%s\n%s", text.c_str(), Shape(item).c_str(),
            valid ? "Follow this element" : "Open separately. No corresponding retained element.");
        if (valid) ImGui::TextColored(DebuggerPalette().builtin, "A [%zu]    %.9g", *j, item.a[*j]);
        else if (j) ImGui::TextWrapped("Mapped to [%zu] outside retained values", *j);
        else if (current != i && pass.events[i].note.empty()) ImGui::TextDisabled("Open separately");
        else if (!pass.events[i].note.empty()) ImGui::TextWrapped("%s", pass.events[i].note.c_str());
        ImGui::PopID();
    };
    for (int i = 0; i < count; ++i) {
        const auto& e = pass.events[i];
        if (e.node != chosen.node || e.module != chosen.module || e.call != chosen.call) continue;
        if (!e.input) {
            std::vector<int> parts;
            for (int j = 0; j < i; ++j) {
                const auto& part = pass.events[j];
                if (part.input && e.node >= 0 && e.pin >= 0 && part.source == e.node && part.output == e.pin &&
                    !part.Structural()) parts.push_back(j);
            }
            if (parts.size() > 1) {
                CardHeading("Contributions before sum");
                const auto offset = backward_history::MapIndex(pass, current, i, v.selected.offset);
                const std::vector<size_t> terms(parts.begin(), parts.end());
                const auto check = offset ? backward_history::CheckBranch(pass, i, *offset, terms) : std::nullopt;
                if (check) {
                    DebuggerStatusPill(check->matches ? "Sum matches" : "Difference",
                        check->matches ? DebuggerTone::Success : DebuggerTone::Warning);
                    ImGui::TextWrapped("Sum %.9g    Received %.9g", check->sum, e.values[*offset]);
                    ImGui::TextWrapped("Gap %.4g    Tolerance %.4g", std::abs(check->residual), check->tolerance);
                } else ImGui::TextWrapped("Select a retained arrival with all contributions to check the sum.");
            }
            for (int j : parts) link(j, report.rows[j].name);
            link(i, parts.size() > 1 ? "Sum" : "Arrives");
        } else {
            link(i, e.op == "Loss" ? "Loss gradient" : "Returns");
            ImGui::PushID(i);
            if (e.source >= 0 && !e.Structural()) {
                int found = -1;
                for (int j = 0; j < count; ++j) {
                    const auto& dest = pass.events[j];
                    if (dest.input || dest.node != e.source || dest.pin != e.output) continue;
                    if (found >= 0) { found = -2; break; }
                    found = j;
                }
                if (found > i) link(found, "To " + pass.events[found].name);
                else if (found == -2) ImGui::TextWrapped("Multiple producer calls. No unique upstream event.");
            }
            ImGui::PopID();
        }
    }
    if (chosen.op == "Split" || chosen.op == "Concatenate") {
        CardHeading("Follow this element");
        ImGui::PushID("slice");
        bool mapped = false;
        for (int i = 0; i < count; ++i) {
            const auto& other = pass.events[i];
            if (other.node == chosen.node || other.input != chosen.input) continue;
            if (!backward_history::MapIndex(pass, current, i, v.selected.offset)) continue;
            link(i, other.name);
            mapped = true;
        }
        if (!mapped) ImGui::TextWrapped("No verified slice and wire for this index.");
        ImGui::PopID();
    }
    if (wide) ImGui::TableNextColumn();
    CardHeading("Tensor values");
    if (v.selected.row == current) {
        ImGui::TextWrapped("%s    %s    %s", row.name.c_str(), row.output.c_str(), Shape(row).c_str());
        if (row.partial) ImGui::TextColored(DebuggerWarning(), "Retained %zu of %zu", row.a.size(), chosen.count);
        if (!row.gap.empty()) ImGui::TextWrapped("%s", row.gap.c_str());
        if (!chosen.note.empty()) ImGui::TextWrapped("%s", chosen.note.c_str());
        if (!row.a.empty()) {
            int offset = int(v.selected.offset);
            ImGui::TextUnformatted("Flat index");
            SameLineIfFits(120.f);
            if (ui::NumberField("##flat", &offset, 0, int(row.a.size())-1, 1, 112.f))
                v.Select({current, size_t(offset)});
            ImGui::SetItemTooltip("Zero-based position in the retained row-major values. Linked split and concatenate pins follow the same element.");
            if (!row.b.empty() && row.gap.empty()) {
                if (ui::SecondaryButton("Inspect tensor")) ImGui::OpenPopup("Recorded tensor");
                TensorDialog(v, row);
                Inspector(v, row);
                Details(v, row);
            } else {
                const size_t j = v.selected.offset;
                ImGui::TextWrapped("A [%zu]    %.9g", j, row.a[j]);
                ImGui::PlotLines("##retained", chosen.values.data(), int(chosen.values.size()), 0, nullptr,
                                 FLT_MAX, FLT_MAX, {ImGui::GetContentRegionAvail().x, 96});
                ImGui::TextWrapped("A only. No comparison for this pin.");
            }
        }
    }
    if (wide) ImGui::EndTable();
}

void Body(View& v) {
    auto& report = *v.report;
    const bool gradients = v.Gradients();
    if (report.blocked) ImGui::TextColored(DebuggerDanger(), "Comparison blocked");
    else {
        if (report.hits) {
            const auto& first = report.rows[report.first.row];
            ImGui::TextColored(DebuggerWarning(), "First observed difference");
            SameLineIfFits(230);
            ImGui::TextWrapped("Epoch %d    %s    %s %s    Offset %zu", first.epoch, Title(first).c_str(),
                first.output.c_str(), td::Coordinate(first.shape, report.first.offset).c_str(), report.first.offset);
        } else if (!report.values) ImGui::TextColored(DebuggerWarning(), "No comparison available");
        else ImGui::TextWrapped("%s", report.uncertain || report.gaps ? "No difference in available values" :
                gradients ? "Recorded gradients within tolerance" : "Recorded outputs within tolerance");
        if (report.values) ImGui::TextWrapped("%zu outside tolerance of %zu values    %s", report.hits, report.values,
                                              Count(report.gaps, "gap").c_str());
        if (gradients && report.values)
            ImGui::TextWrapped("Scan order: epoch, module, parameter name, offset. Backward execution order was not recorded.");
        if (gradients && report.gradient_tensors)
            ImGui::TextWrapped("Tensor coverage    %zu of %zu paired", report.paired_gradients, report.gradient_tensors);
        if (report.values && (report.uncertain || report.gaps))
            ImGui::TextWrapped("Partial evidence. Missing values or unverified alignment can hide an earlier difference.");
        if (ui::PrimaryButton("First difference", report.hits != 0)) v.Select(report.first);
        const auto matched = std::count_if(report.checks.begin(), report.checks.end(),
            [](const auto& c) { return c.status == td::Status::Match; });
        const auto label = v.alignment ? std::string("Hide alignment") :
            "Run alignment   " + to_string(matched) + "/" + to_string(report.checks.size());
        SameLineIfFits(176);
        if (ui::SecondaryButton(label.c_str())) v.alignment = !v.alignment;
        ImGui::SetItemTooltip("Review run settings and inputs. Tensor coverage is counted separately.");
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
    if (gradients && report.gaps) {
        if (ImGui::BeginChild("##gradient_gaps", {0, report.gaps == 1 ? 72.f : 116.f}, ImGuiChildFlags_Borders)) {
            for (int j = 0; j < int(report.rows.size()); ++j) {
                const auto& gap = report.rows[j];
                if (gap.gap.empty()) continue;
                ImGui::PushID(j);
                const auto label = "Epoch " + to_string(gap.epoch) + "   " + Title(gap) + "   " + gap.output;
                if (ImGui::Selectable(label.c_str(), v.selected.row == j)) SelectRow(v, j);
                ImGui::SetItemTooltip("%s\n%s", label.c_str(), gap.gap.c_str());
                ImGui::TextWrapped("%s", gap.gap.c_str());
                ImGui::PopID();
            }
        }
        ImGui::EndChild();
        if (!report.values && !report.gradient_tensors) return;
    }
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
        auto label = "Epoch " + to_string(epoch) + "   " + Count(hits, "difference");
        if (gaps) label += "   " + Count(gaps, "gap");
        if (start) SameLineIfFits(ImGui::CalcTextSize(label.c_str()).x + 30);
        bool active = report.rows[v.selected.row].epoch == epoch;
        if (ui::GhostButton(label.c_str(), true, nullptr, active)) SelectRow(v, target);
        ImGui::SetItemTooltip("%s", label.c_str());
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
    if (gradients) GradientModules(v, wide);
    else {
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
    }
    if (wide) ImGui::TableNextColumn();
    if (gradients) ParameterPicker(v);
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

void RenderDifferenceInspector(const StudioDifferenceView& view) {
    const auto& q = view.draft;
    CardHeading(q.kind == td::Kind::History ? "Backward history" :
                q.kind == td::Kind::Gradients ? "Parameter gradients" : "Forward outputs");
    ImGui::TextWrapped("Reference A    %s", q.a.c_str());
    if (!q.b.empty()) ImGui::TextWrapped("Run B    %s", q.b.c_str());
    if (view.loading) {
        ImGui::TextWrapped("Reading recorded tensors...");
        return;
    }
    if (!view.report || q.a != view.applied.a || q.b != view.applied.b || q.kind != view.applied.kind ||
        view.selected.row < 0 || view.selected.row >= static_cast<int>(view.report->rows.size())) return;
    const auto& row = view.report->rows[view.selected.row];
    ImGui::Spacing();
    ImGui::TextWrapped("Epoch %d    %s", row.epoch, row.name.c_str());
    ImGui::TextWrapped("%s    %s", row.output.c_str(), Shape(row).c_str());
    if (view.History() && view.report->history) {
        const auto& pass = *view.report->history;
        if (view.selected.row < static_cast<int>(pass.events.size()))
            ImGui::TextWrapped("Event #%d    %zu of %zu values retained", view.selected.row + 1,
                               row.a.size(), static_cast<size_t>(pass.events[view.selected.row].count));
    }
    if (!row.gap.empty()) ImGui::TextWrapped("%s", row.gap.c_str());
    const auto index = view.selected.offset;
    if (index < row.a.size()) ImGui::TextWrapped("A [%zu]    %.9g", index, row.a[index]);
    if (index < row.b.size()) ImGui::TextWrapped("B [%zu]    %.9g", index, row.b[index]);
    ImGui::Spacing();
}

void StudioDebuggerPanel::RenderNumericalDifferences() {
    if (!ImGui::BeginChild("##run_difference")) { ImGui::EndChild(); return; }
    if (!differences_ || differences_->draft.project != ProjectManager::Instance().GetProjectRoot()) {
        differences_ = std::make_shared<View>();
        differences_->draft.a = shown_training_run_;
        differences_->draft.project = ProjectManager::Instance().GetProjectRoot();
        if (!history_loaded_ && !history_refresh_in_progress_) RequestRunHistoryRefresh();
    }
    auto& v = *differences_;
    auto& q = v.draft;
    static const char* const modes[] = {"Forward outputs", "Parameter gradients", "Backward history"};
    ImGui::BeginDisabled(v.loading);
    SubViewSelector("##comparison_kind", modes, 3, &v.mode);
    ImGui::EndDisabled();
    const bool history = v.mode == 2;
    const bool entering_history = history && q.kind != td::Kind::History;
    if (history != (q.kind == td::Kind::History)) {
        q.epoch = 0;
        if (history) q.b.clear();
    }
    q.kind = history ? td::Kind::History : v.mode == 1 ? td::Kind::Gradients : td::Kind::Outputs;
    if (history) {
        ImGui::Checkbox("Record backward history", &StudioLiveDebug::record_next_runs);
        ImGui::SetItemTooltip("Applies to future runs in this session. Saves supported sample IDs, transforms, targets, scores and losses. Sparse CSR records rows only. Preference training is excluded. Device reads can slow a batch.");
        studio_update::CaptureOption();
        ImGui::TextWrapped("Epochs 1-8. Training batch 1 stores up to 512 observations and 128 values per pin. Also saves up to 128 validation rows per epoch.");
    } else if (q.kind == td::Kind::Gradients)
        ImGui::TextWrapped("Backward pass on the fixed evaluation batch. Compare how sensitive the loss was to each parameter.");
    else ImGui::TextWrapped("Forward calls in A order. Only recorded epochs are compared.");
    if (ImGui::TreeNode("How to read this")) {
        if (history) ImGui::TextWrapped("OUT receives dL/dY. IN sends dL/dX toward its producer before branch contributions are summed. Observation numbers show host call order, not device timing. Multiple slots can belong to one call.");
        ImGui::TextWrapped("A is the reference. An error above Absolute + Relative x |A| is flagged. Equality passes. Nonfinite values always fail.");
        ImGui::TextWrapped("Offsets and coordinates start at zero. Missing measurements can hide earlier changes.");
        if (q.kind == td::Kind::Gradients) {
            ImGui::TextWrapped("Each named gradient is saved once per module after evaluation backward. Repeated calls share that measurement. Parameters without recorded gradients cannot be inspected.");
            ImGui::TextWrapped("A positive gradient means increasing that parameter slightly would locally increase loss. The optimizer can use different data or combine gradients from several batches.");
        }
        ImGui::TreePop();
    }
    if (!history && q.b.empty()) ImGui::TextWrapped("Choose a second recording. A is the reference for relative tolerance.");
    ImGui::BeginDisabled(v.loading);
    const float width = ImGui::GetContentRegionAvail().x;
    auto run = [&](const char* label, std::string& id, const std::string& other) {
        ImGui::TextUnformatted(label + 2);
        SameLineIfFits(185);
        ImGui::SetNextItemWidth(std::min(265.f, ImGui::GetContentRegionAvail().x));
        const bool optional = &id == &q.b;
        if (ImGui::BeginCombo(label, id.empty() ? (optional && history ? "Inspect A only" : "Select run") : id.c_str(), ImGuiComboFlags_None)) {
            if (optional && ImGui::Selectable(history ? "Inspect A only" : "Clear selection", id.empty())) {
                id.clear();
                q.epoch = 0;
            }
            for (const auto& item : training_run_rows_) {
                if (item.run_id == other) continue;
                const auto name = item.run_id + "   " + item.when + "   " +
                    (item.project.empty() ? "Unknown project" : item.project.substr(0, 8));
                if (ImGui::Selectable(name.c_str(), id == item.run_id)) { id = item.run_id; q.epoch = 0; }
                ImGui::SetItemTooltip("%s\n%s", item.title.c_str(), item.detail.c_str());
            }
            ImGui::EndCombo();
        }
    };
    const bool compact_history = history && width < 560.f && q.b.empty();
    const bool edit_runs = !compact_history || ImGui::TreeNode("Choose runs and tolerances");
    if (edit_runs) {
        run("##A", q.a, q.b);
        if (width > 760) ImGui::SameLine();
        if (ui::SecondaryButton("Swap", !q.b.empty())) std::swap(q.a, q.b);
        ImGui::SetItemTooltip("Make B the reference for relative tolerance.");
        if (width > 760) ImGui::SameLine();
        run("##B", q.b, q.a);
        if (compact_history) ImGui::TreePop();
    } else {
        ImGui::TextWrapped("A    %s", q.a.c_str());
    }
    const bool samePair = q.a == v.applied.a && q.b == v.applied.b && q.kind == v.applied.kind;
    if (v.report && samePair && !v.report->epochs.empty()) {
        const int current = q.epoch ? q.epoch : history ? v.report->epochs.front() : 0;
        if (history && v.report->epochs.size() <= 3 && width >= 285.f) {
            for (int e : v.report->epochs) {
                const auto text = "Epoch " + to_string(e);
                if (e != v.report->epochs.front()) SameLineIfFits(ui::ButtonWidth(text.c_str(), ui::ButtonSize::Small));
                if (ui::GhostButton(text.c_str(), true, nullptr, current == e)) q.epoch = e;
            }
        } else {
            ImGui::SetNextItemWidth(std::min(width, 140.f));
            if (ImGui::BeginCombo("##range", current ? ("Epoch " + to_string(current)).c_str() : "All epochs")) {
                if (!history && ImGui::Selectable("All epochs", !q.epoch)) q.epoch = 0;
                for (int e : v.report->epochs)
                    if (ImGui::Selectable(("Epoch " + to_string(e)).c_str(), current == e)) q.epoch = e;
                ImGui::EndCombo();
            }
        }
        if (edit_runs) SameLineIfFits(200);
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
    if (edit_runs) {
        tolerance("Absolute", v.absolute);
        SameLineIfFits(200);
        tolerance("Relative", v.relative);
    }
    bool valid = Parse(v.absolute, q.absolute) && Parse(v.relative, q.relative);
    const bool edited = !valid || v.applied.absolute != q.absolute || v.applied.relative != q.relative;
    if (edit_runs || !v.report || !samePair || edited) {
        SameLineIfFits(105);
        if (ui::PrimaryButton(history && q.b.empty() ? "Inspect" : "Compare",
                              valid && !q.a.empty() && (history || !q.b.empty()) && q.a != q.b))
            CompareRuns(differences_);
    }
    if (edited) {
        SameLineIfFits(130);
        if (ui::SecondaryButton("Discard edits")) {
            q.absolute = v.applied.absolute; q.relative = v.applied.relative;
            std::snprintf(v.absolute, sizeof(v.absolute), "%s", v.applied_absolute.c_str());
            std::snprintf(v.relative, sizeof(v.relative), "%s", v.applied_relative.c_str());
            if (!q.b.empty()) CompareRuns(differences_);
        }
    } else if (!v.loading && ((entering_history && !q.a.empty()) ||
               (v.report && samePair && q.epoch != v.applied.epoch)))
        CompareRuns(differences_);
    ImGui::EndDisabled();
    ImGui::Separator();
    if (v.loading) ImGui::TextDisabled("Checking alignment and reading saved tensors...");
    else if (!valid) ImGui::TextWrapped("Enter finite, nonnegative tolerances.");
    else if (!v.error.empty()) ImGui::TextWrapped("%s", v.error.c_str());
    else if (history && q.a.empty()) ImGui::TextWrapped("Record training, then refresh Runs to choose A.");
    else if (!history && q.b.empty()) {
        if (training_run_rows_.size() < 2) ImGui::TextWrapped("Save a second training run with layer captures, then refresh Runs.");
        else ImGui::TextWrapped("Choose B to enable Compare. Use Swap to make it the reference.");
    }
    else if (q.a == q.b) ImGui::TextWrapped("Choose two different recordings.");
    else if (edited || !samePair || !v.report || q.kind != v.applied.kind)
        ImGui::TextWrapped("%s", history && q.b.empty() ? "Choose Inspect to load this training pass." :
                                                         "Choose Compare to apply this selection.");
    else if (history) HistoryBody(v);
    else Body(v);
    ImGui::EndChild();
}
}  // namespace cyxwiz
