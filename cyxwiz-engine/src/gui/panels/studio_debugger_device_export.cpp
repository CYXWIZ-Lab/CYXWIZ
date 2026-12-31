// Studio Debugger > Overview > Compare. The controls and the inspector share one reader.
#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "../../core/studio_device_export.h"
#include "../../core/studio_device_onnx.h"
#include "../../core/graph_model.h"
#include "../../core/live_graph_compile.h"
#include "../../core/project_manager.h"
#include "../ui_widgets.h"
#include "../icons.h"
#include <cyxwiz/device.h>
#include <cmath>
#include <cstdio>
namespace cyxwiz {
namespace dc = device_compare;
namespace {
using std::to_string;
using Route = dc::Route;
std::string Number(double v) {
    char buf[50];
    if (!std::isfinite(v))
        return "Nonfinite";
    std::snprintf(buf, sizeof buf, "%.8g", v);
    return buf;
}
void Line(const std::string& text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Hint(const std::string& text) {
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal) || ImGui::IsItemActive() ||
        ImGui::IsItemClicked() || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup))
        return;
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 21);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}
void Pair(const char* k, const std::string& v, ImVec4 color = DebuggerText()) {
    Line(k);
    RightAlignOnLine(ImGui::CalcTextSize(v.c_str()).x);
    Line(v, color);
}
bool Action(const char* name, const std::string& tip, bool enabled = true) {
    const bool clicked = ui::SecondaryButton(name, enabled, "There are no differences to visit.");
    if (enabled)
        Hint(tip);
    return clicked;
}
bool Link(const std::string& name, const std::string& tip) {
    bool chosen = ui::LinkButton(name.c_str());
    if (!chosen)
        Hint(tip);
    return chosen;
}
std::string Name(const dc::Boundary& c) { return c.name + " #" + to_string(c.node); }
std::string Shape(const dc::Boundary& c) {
    return "Float32  " + to_string(c.rows) + " × " + to_string(c.cols);
}
bool RouteSelector(const char* label, dc::Target& target, bool allow_export) {
    bool changed = false;
    ImGui::PushID(label);
    Line(label, DebuggerBright());
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##route", dc::RouteName(target.route))) {
        for (Route route :
             {Route::CPU, Route::CUDA, Route::OpenCL, Route::Mapped, Route::Fused, Route::Outputs}) {
            if (route >= Route::Mapped && (!allow_export || !dc::HasOnnx()))
                break;
            if (ImGui::Selectable(dc::RouteName(route), target.route == route) && route != target.route) {
                changed = true;
                target = {route};
            }
        }
        ImGui::EndCombo();
    }
    Hint(allow_export ? "Run the same inputs and weights on a second device or an in-memory ONNX export."
                      : "Reproduce the recorded outputs first. No other device will be substituted.");
    if (!target.Export()) {
        Line("Device index");
        SameLineIfFits(72);
        changed |= ui::NumberField(
            "##index", &target.index, 0, 255, 0, 72,
            "ArrayFire device number for this backend. A missing device stops the comparison.");
    } else
        Line("ONNX Runtime CPU  ·  Opset 17");
    ImGui::PopID();
    return changed;
}
} // namespace
struct StudioDebuggerPanel::DeviceExportView {
    std::string run, project, label;
    uint64_t revision = 0;
    int epoch = 0, page = 1;
    bool isolated = false, wide = false, beside = false;
    dc::Settings settings;
    dc::Tolerance tolerance;
    dc::Result result;
    dc::Point point;
    dc::Report report;
    std::shared_ptr<dc::Progress> job;
    std::vector<std::pair<int, std::string>> scopes{{-1, "All Dense and ReLU calls"}};
    ~DeviceExportView() {
        if (job)
            job->cancel = true;
    }
    void Clear() {
        if (job)
            job->cancel = true;
        job.reset();
        result = {};
        report = {};
        isolated = false;
        point = {};
        page = 1;
    }
    void Scan() {
        report = dc::Compare(result, tolerance);
        point = report.jump;
        isolated = false;
        page = 1;
    }
    void Select(dc::Point p, int view = 1) {
        if (point.call != p.call)
            isolated = false;
        point = p;
        page = view;
    }
    void Pick(size_t i, int view) {
        const auto& stats = report.stats[i];
        Select({i, point.call == i ? point.offset : stats.count ? stats.first : stats.largest}, view);
    }
    void Launch(StudioDebuggerPanel& panel) {
        Clear();
        auto request = std::make_shared<controlled::Request>();
        request->recipe.graph = panel.current_graph();
        request->run = run;
        request->label = label;
        auto work = job = std::make_shared<dc::Progress>();
        auto output = std::make_shared<dc::Result>();
        std::weak_ptr<DeviceExportView> weak = panel.device_export_;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: device and export",
            [request, work, output, config = settings](LambdaTask&) {
                *output = dc::Read(*request, config, *work);
            },
            nullptr,
            [work, output, weak](bool ok, const std::string&) {
                auto self = weak.lock();
                if (!self || self->job != work || work->cancel)
                    return;
                self->job.reset();
                if (!ok)
                    output->error = "The evaluation reader stopped. Reopen the saved run.";
                self->result = std::move(*output);
                self->Scan();
            });
    }
    void Setup(StudioDebuggerPanel& panel) {
        BeginCard("##setup");
        const float unit = ImGui::GetFontSize();
        const float room = ImGui::GetContentRegionAvail().x;
        const bool row = room >= 48 * unit;
        if (row)
            ImGui::BeginGroup();

        bool changed = false;
        auto block = [&](const char* key, auto draw) {
            if (row) {
                ImGui::BeginChild(key, ImVec2((room - 3 * ImGui::GetStyle().ItemSpacing.x) * .25f, 0),
                                  ImGuiChildFlags_AutoResizeY);
            }
            draw();
            if (row)
                ImGui::EndChild();
        };
        block("##run", [&] {
            Line("Saved evaluation", DebuggerBright());
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##epoch", ("Epoch " + to_string(epoch)).c_str())) {
                for (const auto& item : panel.shown_training_captures_)
                    if (item.epoch > 0 &&
                        ImGui::Selectable(("Epoch " + to_string(item.epoch)).c_str(), epoch == item.epoch) &&
                        epoch != item.epoch) {
                        epoch = item.epoch;
                        label = item.label;
                        changed = true;
                    }
                ImGui::EndCombo();
            }
            Hint("Both routes read the same fixed evaluation, prepared input and parameters.");
            ImGui::SetNextItemWidth(-1);
            const auto choice = std::find_if(scopes.begin(), scopes.end(),
                                             [&](auto& c) { return c.first == settings.single_node; });
            if (ImGui::BeginCombo("##scope", choice->second.c_str())) {
                for (const auto& [id, name] : scopes)
                    if (ImGui::Selectable(name.c_str(), id == settings.single_node) &&
                        id != settings.single_node) {
                        settings.single_node = id;
                        changed = true;
                    }
                ImGui::EndCombo();
            }
            Hint("Choose a single call to test only its recorded input, including the last layer after an "
                 "LSTM.");
        });
        if (row)
            ImGui::SameLine();
        block("##a", [&] { changed |= RouteSelector("A   Reference", settings.a, false); });
        if (row)
            ImGui::SameLine();
        block("##b", [&] { changed |= RouteSelector("B   Target", settings.b, true); });
        if (row)
            ImGui::SameLine();
        block("##tol", [&] {
            ui::NumberFieldOptions opt;
            opt.min = 0;
            opt.max = 1;
            opt.format = "%.8g";
            opt.width = ImGui::GetContentRegionAvail().x;
            const bool pair = opt.width > 12 * unit;
            if (pair)
                opt.width = (opt.width - ImGui::GetStyle().ItemSpacing.x) * .5f;
            ImGui::BeginGroup();
            Line("Absolute");
            opt.hint = "Fixed allowance from 0 to 1. Default 1e-6.";
            bool edit = ui::NumberField("##abs", &tolerance.absolute, opt);
            ImGui::EndGroup();
            if (pair)
                ImGui::SameLine();
            ImGui::BeginGroup();
            Line("Relative");
            opt.hint = "Fraction of the reference magnitude from 0 to 1. Default 1e-5.";
            edit |= ui::NumberField("##rel", &tolerance.relative, opt);
            ImGui::EndGroup();
            bool exact = !tolerance.absolute && !tolerance.relative;
            if (Link(exact ? "Defaults" : "Exact",
                     exact ? "Restore the standard allowances." : "Count every nonzero difference.")) {
                tolerance = exact ? dc::Tolerance{} : dc::Tolerance{0, 0};
                edit = true;
            }
            if (!exact && (tolerance.absolute != 1e-6 || tolerance.relative != 1e-5)) {
                SameLineIfFits(5 * unit);
                if (ui::LinkButton("Defaults")) {
                    tolerance = {};
                    edit = true;
                }
            }
            if (edit)
                Scan();
        });
        if (row) {
            ImGui::EndGroup();
        }
        if (changed)
            Clear();
        if (job) {
            static const char* steps[] = {"Checking fixed inputs", "Recovering reference", "Running target",
                                          "Finishing"};
            Line(steps[std::clamp(job->step.load(), 0, 3)], DebuggerInfo());
            if (Action("Cancel", "Discard the result and stop before the next operation."))
                Clear();
        } else {
            if (ui::PrimaryButton(ICON_FA_PLAY "  Compare", panel.current_graph && epoch > 0,
                                  "Open a graph and choose a saved evaluation."))
                Launch(panel);
            Hint("Check both routes without training or changing the active device.");
            SameLineIfFits(14 * unit);
            Line(settings.b.Export() ? "New in-memory export from this snapshot. No file is written."
                                     : "One warm-up and three repeats per device.");
        }
        EndCard();
    }
    void Summary() {
        const auto& first = result.calls[report.jump.call];
        const bool partial = report.Partial();
        const char* jump = report.different ? (partial ? "First visible difference" : "First difference")
                                            : "Largest difference";
        const std::string tag = first.Fused() ? "Fused #" + to_string(result.calls[first.group].node) +
                                                    " → #" + to_string(first.node)
                                              : Name(first);
        BeginCard("##verdict");
        Line(report.different
                 ? std::string(jump) + "  ·  " + tag + " " + dc::Coordinate(first, report.jump.offset)
             : partial       ? "Visible outputs agree  ·  incomplete coverage"
             : result.single ? "Selected call agrees"
                             : "All mapped values agree",
             report.different || partial ? DebuggerWarning() : DebuggerSuccess());
        Line(to_string(report.different) + " of " + to_string(report.total) + " outside tolerance   ·   " +
             to_string(report.visible) + " of " + to_string(result.calls.size()) +
             " calls visible   ·   Max Δ " + Number(report.peak));
        if (partial)
            Line("Hidden calls could differ earlier.");
        if (result.single)
            Line("Only the selected call was tested from its saved input.");
        if (!tolerance.absolute && !tolerance.relative)
            Line("Exact comparison is active. Choose Defaults to restore standard tolerances.");
        if (Action(jump, partial
                             ? "Visit the earliest visible mismatch. Hidden operations cannot be verified."
                             : "Jump to the reported element in recorded call order."))
            Select(report.jump);
        if (partial) {
            SameLineIfFits(11 * ImGui::GetFontSize());
            if (Link("Use mapped export", "Build a separate export exposing every call.")) {
                settings.b.route = Route::Mapped;
                Clear();
            }
        }
        EndCard();
    }
    void Paths() {
        CardHeading("Model paths");
        Line("Recorded call order");
        for (size_t i = 0; i < result.calls.size(); ++i) {
            const auto& c = result.calls[i];
            ImGui::PushID(int(i));
            if (ImGui::Selectable((to_string(i + 1) + "   " + Name(c)).c_str(), point.call == i))
                Pick(i, 1);
            Hint(Name(c) + "   Call 1   OUT " + to_string(c.pin));
            Line(
                (c.parent < 0 ? "Input" : "From #" + to_string(result.calls[c.parent].node)) + "   OUT " +
                    to_string(c.pin) + "   " +
                    (c.Visible() ? to_string(report.stats[i].count) + "/" + to_string(c.b.size()) : "Hidden"),
                !c.Visible()            ? DebuggerMuted()
                : report.stats[i].count ? DebuggerWarning()
                                        : DebuggerSuccess());
            ImGui::PopID();
        }
        ImGui::Spacing();
        CardHeading("Earliest by path");
        for (size_t i = 0; i < result.calls.size(); ++i) {
            if (!result.calls[i].terminal)
                continue;
            int first = -1;
            bool gap = false;
            for (int j = int(i); j >= 0; j = result.calls[j].parent) {
                if (!result.calls[j].Visible())
                    gap = true;
                if (report.stats[j].count)
                    first = j;
            }
            Line(Name(result.calls[i]));
            if (first < 0)
                Line(gap ? "Partial coverage" : "Agrees", gap ? DebuggerMuted() : DebuggerSuccess());
            else {
                ImGui::PushID(int(i));
                const auto index = report.stats[first].first;
                if (Link(std::string(gap ? "Visible #" : "#") + to_string(result.calls[first].node) + " " +
                             dc::Coordinate(result.calls[first], index),
                         "Visit the first observed difference on this branch."))
                    Select({size_t(first), index});
                ImGui::PopID();
            }
        }
    }
    void Mapping() {
        CardHeading("Call mapping");
        Line(settings.b.Export() ? "Source → ONNX" : "Source → device operation");
        for (size_t i = 0; i < result.calls.size(); ++i) {
            const auto& c = result.calls[i];
            ImGui::PushID(int(i));
            if (ImGui::Selectable(Name(c).c_str(), point.call == i))
                Pick(i, 3);
            Hint(Name(c) + "   Call 1   OUT " + to_string(c.pin));
            Line("Call 1   OUT " + to_string(c.pin) + "   " + (c.Visible() ? "" : "Source ") + Shape(c));
            Line(c.operation + (c.target.empty() ? "" : " → " + c.target),
                 c.Visible() ? DebuggerAccentText() : DebuggerMuted());
            if (c.Fused())
                Line("Group #" + to_string(result.calls[c.group].node) + " → #" + to_string(c.node));
            if (!c.relu && c.Visible() && settings.b.Export())
                Line("Weights transposed by Gemm");
            if (i == point.call) {
                if (c.Visible()) {
                    if (Link("Inspect output", "Return to this call and its selected element."))
                        page = 1;
                } else
                    Missing(i);
            }
            ImGui::Spacing();
            ImGui::PopID();
        }
    }
    void Missing(size_t index) {
        Line("No target tensor is exposed at this boundary.", DebuggerWarning());
        for (size_t i = 0; i < result.calls.size(); ++i)
            if (result.calls[i].group == int(index)) {
                if (Link("Inspect group output", "Only the output after both operations is available."))
                    Pick(i, 1);
                return;
            }
    }
    void Grid() {
        const auto& c = result.calls[point.call];
        const auto& s = report.stats[point.call];
        Line(Name(c), DebuggerBright());
        Line("Call 1   OUT " + to_string(c.pin) + "   " + Shape(c));
        if (!c.Visible()) {
            Missing(point.call);
            return;
        }
        if (c.Fused())
            Line("Combined output. Neither operation can be blamed individually.");
        const float u = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x;
        const size_t span = std::min(c.cols, size_t(std::clamp(int((w - 3 * u) / (1.85f * u)), 1, 16)));
        const size_t row = point.offset / c.cols, col = point.offset % c.cols;
        const size_t top = row / 8 * 8, left = col / span * span;
        const size_t bottom = std::min(top + 8, c.rows), right = std::min(left + span, c.cols);
        Line("Batch row × channel   " + dc::Coordinate(c, point.offset));
        const float cell = std::max(5.f, (w - 3 * u) / float(span));
        const auto pos = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        for (size_t j = left; j < right; ++j) {
            const float x = pos.x + 3 * u + float(j - left) * cell;
            const auto axis_label = to_string(j);
            const float tw = ImGui::CalcTextSize(axis_label.c_str()).x;
            if (tw < cell - 1)
                draw->AddText({x + (cell - tw) * .5f, pos.y}, DebuggerU32(DebuggerMuted()), axis_label.c_str());
        }
        for (size_t i = top; i < bottom; ++i) {
            const float y = pos.y + u * 1.4f + float(i - top) * 1.9f * u;
            draw->AddText({pos.x, y + u * .3f}, DebuggerU32(DebuggerMuted()), to_string(i).c_str());
            for (size_t j = left; j < right; ++j) {
                size_t t = i * c.cols + j;
                const double d = dc::Delta(c.a[t], c.b[t]);
                bool hit = d > tolerance.Limit(c.a[t]);
                const auto color = hit ? DebuggerWarning() : DebuggerSuccess();
                const float x = pos.x + 3 * u + float(j - left) * cell;
                const ImVec2 a{x + 1, y}, b{x + cell - 1, y + 1.65f * u};
                float heat = hit ? (std::isfinite(d) ? float(std::sqrt(d / s.peak)) : 1.f) : 0;
                draw->AddRectFilled(a, b, DebuggerU32(color, .14f + .43f * heat), 3);
                const ImVec2 m{(a.x + b.x) / 2, (a.y + b.y) / 2};
                if (hit)
                    draw->AddQuadFilled({m.x - 4, m.y}, {m.x, m.y - 4}, {m.x + 4, m.y}, {m.x, m.y + 4},
                                        DebuggerU32(color));
                else
                    draw->AddCircleFilled(m, 2, DebuggerU32(color));
                ImGui::SetCursorScreenPos(a);
                ImGui::PushID(int(t));
                if (ImGui::InvisibleButton("##cell", {b.x - a.x, b.y - a.y})) {
                    point.offset = t;
                    if (!wide && !beside)
                        page = 2;
                }
                if (point.offset == t || ImGui::IsItemHovered())
                    draw->AddRect(a, b, DebuggerU32(DebuggerAccentText()), 3, 0, 2);
                Hint(dc::Coordinate(c, t) + "   Δ " + Number(d) +
                     (hit ? "   Outside limit" : "   Within limit"));
                ImGui::PopID();
            }
        }
        ImGui::SetCursorScreenPos({pos.x, pos.y + u * (1.4f + float(bottom - top) * 1.9f)});
        Line("Within " + to_string(c.b.size() - s.count) + "    Outside " + to_string(s.count) +
             "    Selected " + dc::Coordinate(c, point.offset));
        if (span < c.cols || c.rows > 8) {
            int item = int(point.offset);
            Line("Element");
            SameLineIfFits(u * 9);
            if (ui::NumberField("##gridItem", &item, 0, int(c.a.size() - 1), 1, 9 * u,
                                "Zero-based offset. Jump to any row or channel."))
                point.offset = size_t(item);
        }
        if (Action("Previous", "Previous difference across recorded calls.", report.different != 0)) {
            Select(dc::Next(result, report, tolerance, point, true));
            return;
        }
        SameLineIfFits(ui::ButtonWidth("Next", ui::ButtonSize::Small));
        if (Action("Next", "Next difference across recorded calls.", report.different != 0)) {
            Select(dc::Next(result, report, tolerance, point, false));
            return;
        }
        SameLineIfFits(7 * u);
        if (Link("Call mapping", "Check the source pin, target operation and visibility."))
            page = 3;
        if (!wide && !beside) {
            Follow();
            if (page != 1)
                return;
        }
        if (c.isolated.empty())
            return;
        ImGui::Spacing();
        Line("Does this call reproduce the change?", DebuggerBright());
        Line("Use the original input to exclude upstream changes.");
        if (ui::SecondaryButton(isolated ? "Hide isolated result" : "Replay this call"))
            isolated = !isolated;
        if (!isolated && !ImGui::IsItemClicked())
            Hint("Show the separate ONNX run of this call using its recorded input.");
        if (isolated) {
            const auto& local = report.replay[point.call];
            Line(local.count ? "Difference reproduced in this call"
                 : s.count   ? "Difference disappears at the saved input"
                             : "Isolated output agrees",
                 local.count ? DebuggerWarning() : DebuggerSuccess());
            Line(to_string(local.count) + " of " + to_string(c.b.size()) + " outside tolerance   Max Δ " +
                 Number(local.peak));
            Line("Target " + Number(c.isolated[point.offset]) + " at " + dc::Coordinate(c, point.offset));
        }
    }
    void Follow() {
        for (size_t i = 0; i < result.calls.size(); ++i)
            if (result.Related(point.call, i)) {
                const auto& c = result.calls[point.call];
                if (Link("Follow " + dc::Coordinate(c, point.offset) + " to #" +
                             to_string(result.calls[i].node),
                         "Inspect the same row and channel across the connected ReLU.")) {
                    Select({i, point.offset}, wide || beside ? 1 : 2);
                    break;
                }
            }
    }
    void Tensor() {
        if (result.calls.empty())
            return;
        const auto& c = result.calls[point.call];
        CardHeading("Tensor inspector");
        if (!c.Visible()) {
            Missing(point.call);
            return;
        }
        int item = int(point.offset);
        Line("Element   0–" + to_string(c.a.size() - 1));
        if (ui::NumberField("##item", &item, 0, int(c.a.size() - 1), 1,
                            std::min(110.f, std::max(44.f, ImGui::GetContentRegionAvail().x - 80)),
                            "Enter the zero-based row-major offset."))
            point.offset = size_t(item);
        const auto i = point.offset;
        const auto a = c.a[i], b = c.b[i];
        const double delta = dc::Delta(a, b), limit = tolerance.Limit(a);
        Line(Name(c) + "  " + dc::Coordinate(c, i), DebuggerBright());
        Line(delta > limit ? "Outside limit" : "Within limit",
             delta > limit ? DebuggerWarning() : DebuggerSuccess());
        Pair("A   Reference", Number(a), DebuggerInfo());
        Pair("B   Target", Number(b), DebuggerAccentText());
        Pair("Absolute Δ", Number(delta));
        Pair("Allowed", Number(limit));
        Pair("Relative Δ", a ? Number(delta / std::abs(a)) : delta ? "Undefined at zero" : "0");
        const size_t col = i % c.cols, base = i - col, start = col / 128 * 128,
                     n = std::min(size_t(128), c.cols - start);
        Line("Row " + to_string(i / c.cols) + "   Channels " + to_string(start) + "–" +
             to_string(start + n - 1));
        const float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetFontSize() * 5;
        auto pos = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (auto* values : {&c.a, &c.b})
            for (size_t j = 0; j < n; ++j) {
                const double v = (*values)[base + start + j];
                if (std::isfinite(v)) {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
        auto X = [&](size_t j) { return pos.x + 3 + (w - 6) * (n == 1 ? .5f : float(j) / float(n - 1)); };
        draw->AddRectFilled(pos, {pos.x + w, pos.y + h}, DebuggerU32(DebuggerMuted(), .09f), 4);
        const auto x = X(col - start);
        draw->AddLine({x, pos.y}, {x, pos.y + h}, DebuggerU32(DebuggerMuted()));
        for (auto* values : {&c.a, &c.b}) {
            ImVec2 prev;
            bool valid = false;
            const auto color = DebuggerU32(values == &c.a ? DebuggerInfo() : DebuggerAccentText());
            for (size_t j = 0; j < n; ++j) {
                const double v = (*values)[base + start + j];
                if (!std::isfinite(v)) {
                    valid = false;
                    continue;
                }
                ImVec2 p{X(j), pos.y + 3 + (h - 6) * (hi == lo ? .5f : float((hi - v) / (hi - lo)))};
                if (valid)
                    draw->AddLine(prev, p, color, values == &c.a ? 3.f : 1.3f);
                if (!valid || j == col - start)
                    draw->AddCircleFilled(p, 2, color);
                prev = p;
                valid = true;
            }
        }
        ImGui::Dummy({w, h});
        Line("Allowed = absolute + relative × |A|");
        if (!wide && !beside && Link("Show in grid", "Return to this row and channel."))
            page = 1;
        Follow();
    }
    void Evidence() {
        if (!ImGui::CollapsingHeader("Evidence & repeat checks"))
            return;
        Line("Saved run " + run + "   Epoch " + to_string(epoch));
        Pair("Baseline max Δ", Number(result.baseline));
        Pair("Recovery limit", "1e-5");
        Pair("Reader time", Number(result.elapsed_ms) + " ms");
        Pair("Snapshot payload", to_string(result.snapshot_bytes) + " B");
        Pair("Retained values", to_string(result.ValueBytes()) + " B");
        for (auto* m : {&result.reference, &result.target}) {
            Line(std::string(m == &result.reference ? "A   " : "B   ") + m->name, DebuggerBright());
            Pair("Repeat max Δ", Number(m->spread));
            Line("Three trials in ms   " + Number(m->ms[0]) + "   " + Number(m->ms[1]) + "   " +
                 Number(m->ms[2]));
            if (m->artifact.empty()) {
                Pair("Input and weights", to_string(m->uploaded) + " B");
                Pair("Output reads", to_string(m->reads) + "   " + to_string(m->read) + " B");
            } else {
                Pair("ONNX artifact", m->artifact);
                Pair("Temporary shared memory", to_string(m->exchange_bytes) + " B");
                Line("Generated from these saved calls. No external file was tested. Isolated calls use "
                     "separate graphs.");
            }
        }
        Line("One warm-up per route. Times include output reads and omit session setup. Bytes count "
             "ArrayFire API payloads per evaluation. Physical bus traffic is unmeasured.");
        Line("A is a verified reconstruction. This does not identify the original training hardware or "
             "verify raw preprocessing.");
    }
};
void StudioDebuggerPanel::RenderDeviceExport(bool inspector) {
    auto& state = device_export_;
    const auto rev = live_compile_ ? live_compile_->GraphRevision() : 0;
    const auto project = StudioProjectKey(ProjectManager::Instance().GetProjectRoot());
    if (state && (state->revision != rev || state->project != project || state->run != shown_training_run_))
        state.reset();
    if (RecordingBusy() || !shown_training_record_ || !shown_training_read_) {
        state.reset();
        if (!inspector)
            Line("Finish the active task and open a saved training run.");
        return;
    }
    if (inspector) {
        if (state && inspector_beside_workspace_)
            state->Tensor();
        return;
    }
    if (!state) {
        state = std::make_shared<DeviceExportView>();
        state->run = shown_training_run_;
        state->project = project;
        state->revision = rev;
        for (const auto& item : shown_training_captures_)
            if (item.epoch > state->epoch) {
                state->epoch = item.epoch;
                state->label = item.label;
            }
        const auto selected = Device::GetProcessDevice();
        if (selected) {
            state->settings.a = {selected->type == DeviceType::CUDA     ? Route::CUDA
                                 : selected->type == DeviceType::OPENCL ? Route::OpenCL
                                                                        : Route::CPU,
                                 selected->device_id};
        }
        state->settings.b.route = dc::HasOnnx()                           ? Route::Mapped
                                  : state->settings.a.route == Route::CPU ? Route::CUDA
                                                                          : Route::CPU;
        for (const auto& node : Recording().nodes)
            if (node.type == int(gui::NodeType::Dense) || node.type == int(gui::NodeType::ReLU))
                state->scopes.emplace_back(node.id, "Only " + node.name + " #" + to_string(node.id));
    }
    auto& v = *state;
    if (!v.epoch) {
        Line("No saved evaluation. Record layer snapshots during training first.");
        return;
    }
    ImGui::BeginChild("##deviceComparison");
    const float u = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x;
    v.beside = inspector_beside_workspace_;
    const bool embedded = !v.beside && w >= 65 * u;
    v.wide = embedded || (v.beside && w >= 44 * u);
    if ((v.wide || v.beside) && v.page == 2)
        v.page = 1;
    if (v.result.calls.empty() || w >= 48 * u || ImGui::CollapsingHeader("Evaluation settings"))
        v.Setup(*this);
    if (!v.result.error.empty()) {
        Line("No comparison", DebuggerWarning());
        Line(v.result.error, DebuggerText());
    } else if (!v.job && v.result.calls.empty()) {
        Line("Do both routes give the same values?", DebuggerBright());
        Line("Choose the reference that reproduces this epoch. The target uses the same prepared input and "
             "weights. For other architectures choose one recorded Dense or ReLU call.");
        if (!dc::HasOnnx())
            Line("ONNX Runtime and export support are unavailable in this build.");
    }
    if (!v.result.calls.empty())
        v.Summary();
    if (!v.result.calls.empty()) {
        if (v.wide) {
            if (v.page == 3 && Link("Back to grid", "Return to the selected output."))
                v.page = 1;
            if (ImGui::BeginTable("##compareLayout", embedded ? 3 : 2, ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("Paths", ImGuiTableColumnFlags_WidthStretch, 1);
                ImGui::TableSetupColumn("Output", ImGuiTableColumnFlags_WidthStretch, 1.8f);
                if (embedded)
                    ImGui::TableSetupColumn("Tensor", ImGuiTableColumnFlags_WidthStretch, 1.12f);
                ImGui::TableNextColumn();
                BeginCard("##paths");
                v.Paths();
                EndCard();
                ImGui::TableNextColumn();
                BeginCard("##middle");
                if (v.page == 3)
                    v.Mapping();
                else
                    v.Grid();
                EndCard();
                if (embedded) {
                    ImGui::TableNextColumn();
                    BeginCard("##inspect");
                    v.Tensor();
                    EndCard();
                }
                ImGui::EndTable();
            }
        } else {
            const char* tabs[] = {"Paths", "Grid", "Tensor", "Map"};
            const char* beside[] = {"Paths", "Grid", "Map"};
            int tab = v.beside && v.page == 3 ? 2 : v.page;
            SubViewSelector("##devices", v.beside ? beside : tabs, v.beside ? 3 : 4, &tab);
            v.page = v.beside && tab == 2 ? 3 : tab;
            BeginCard("##detail");
            if (v.page == 0)
                v.Paths();
            else if (v.page == 1)
                v.Grid();
            else if (v.page == 2)
                v.Tensor();
            else
                v.Mapping();
            EndCard();
        }
        v.Evidence();
    }
    ImGui::EndChild();
}
} // namespace cyxwiz
