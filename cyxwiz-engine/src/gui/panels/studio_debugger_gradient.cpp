#include "../../core/execution_device_preferences.h"
#include "../../core/live_graph_compile.h"
#include "../../core/studio_gradient_check.h"
#include "../icons.h"
#include "../ui_widgets.h"
#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace gc = gradient;
namespace {
using std::to_string;
std::string Number(double v, const char* fmt = "%.7g") {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v);
    return buf;
}
void Line(const std::string& text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Hint(const std::string& text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", text.c_str());
}
void Pair(const char* key, const std::string& value, ImVec4 color = DebuggerBright()) {
    Line(key);
    RightAlignOnLine(ImGui::CalcTextSize(value.c_str()).x);
    Line(value, color);
}
std::string ShortRun(const std::string& id) {
    return "#" + id.substr(id.size() > 6 ? id.size() - 6 : 0);
}
std::string Coordinate(const gc::Settings& s) {
    auto row = to_string(s.offset / s.target.cols);
    return "[" + row + (s.target.kind == gc::Kind::Bias ? "" : ", " + to_string(s.offset % s.target.cols)) +
           "]";
}
ImVec4 Color(gc::Status s) {
    if (s == gc::Status::Agree)
        return DebuggerSuccess();
    if (s == gc::Status::Different || s == gc::Status::Invalid)
        return DebuggerDanger();
    return DebuggerWarning();
}
void Plot(const gc::Result& r) {
    auto& q = r.probes[2];
    if (q.status == gc::Status::Invalid)
        return;
    const float u = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x, h = 9 * u;
    const auto a = ImGui::GetCursorScreenPos();
    auto* draw = ImGui::GetWindowDrawList();
    const float x = a.x + w / 2, y = a.y + h / 2;
    const double d = r.backward * q.step, lo = q.minus - r.base, hi = q.plus - r.base;
    const double scale = .37 * h / std::max({1e-20, std::abs(lo), std::abs(hi), std::abs(d)});
    auto point = [&](float t, double v) { return ImVec2(x + t * .39f * w, y - float(v * scale)); };
    draw->AddRectFilled(a, {a.x + w, a.y + h}, DebuggerU32(DebuggerInputBg()), 6);
    draw->AddLine({x, a.y + 5}, {x, a.y + h - 5}, DebuggerU32(DebuggerMuted(), .3f));
    draw->AddLine({a.x + 5, y}, {a.x + w - 5, y}, DebuggerU32(DebuggerMuted(), .3f));
    for (int i = -1; i < 1; ++i)
        draw->AddLine(point(float(i), i ? lo : 0), point(float(i + 1), i ? 0 : hi),
                      DebuggerU32(DebuggerInfo()), 2.5f);
    for (int i = -12; i < 12; ++i) {
        float t = i / 12.f;
        draw->AddLine(point(t, t * d), point(t + .045f, (t + .045f) * d), DebuggerU32(DebuggerAccentText()),
                      2);
    }
    for (int i = -1; i <= 1; ++i)
        draw->AddCircleFilled(point(float(i), i < 0 ? lo : i ? hi : 0), 3.5f, DebuggerU32(DebuggerBright()));
    ImGui::Dummy({w, h});
    Hint("Change in loss at -h, zero and +h. The dashed line predicts the change "
         "from backward.");
    Line("Solid   Measured loss change", DebuggerInfo());
    SameLineIfFits(12 * u);
    Line("Dashed   Backward", DebuggerAccentText());
}
} // namespace
struct StudioDebuggerPanel::GradientView {
    gc::Settings settings;
    gc::Result result;
    std::shared_ptr<std::atomic_bool> stop;
    std::optional<PendingExecutionDeviceSelection> device;
    uint64_t revision = 0, capture = 0;
    std::string project, run, label;
    int page = 1;
    bool pending = true, reveal = false, columns = false;
    ~GradientView() { Cancel(); }
    void Cancel() {
        if (stop)
            *stop = true;
        stop.reset();
        pending = false;
    }
    void Again(int next = 1) {
        Cancel();
        pending = true;
        page = next;
    }
    void Select(const gc::Target& t, int next) {
        if (t.rows != settings.target.rows || t.cols != settings.target.cols)
            settings.offset = 0;
        settings.target = t;
        Again(next);
    }
    void Outcome();
    void Path();
    void TensorMap();
    void Setup(StudioDebuggerPanel& panel, bool ready, bool wide);
};

void StudioDebuggerPanel::GradientView::Outcome() {
    auto& r = result;
    BeginCard("##verdict");
    if (stop || pending) {
        Line("Checking baseline and five step sizes...", DebuggerInfo());
        if (ui::SecondaryButton("Cancel")) {
            Cancel();
            result = {};
            page = 0;
        }
    } else if (!r.complete) {
        Line(r.error.empty() ? "Choose a saved epoch and run the check." : r.error, DebuggerWarning());
        if (r.compared)
            Pair("Largest baseline error", Number(r.peak));
        if (!r.error.empty() && ui::SecondaryButton("Recheck original"))
            Again();
        Hint("Read the same recording and epoch again. A different graph or "
             "missing data must be restored first.");
    } else {
        const auto& q = r.probes[2];
        auto [title, detail] = gc::Describe(q.status);
        const bool good = q.status == gc::Status::Agree;
        Line((good ? ICON_FA_CIRCLE_CHECK "  " : ICON_FA_TRIANGLE_EXCLAMATION "  ") + title, Color(q.status));
        Line(r.settings.target.label + "   " + (r.settings.vector ? "Seed 125" : Coordinate(r.settings)),
             DebuggerAccentText());
        Line(detail);
        if (q.status == gc::Status::Rounding && settings.step < .01 && ui::LinkButton("Use a 0.01 step")) {
            settings.step = .01;
            Again();
        }
    }
    EndCard();
    if (!r.complete || stop || pending)
        return;
    BeginCard("##slopes");
    CardHeading(ICON_FA_CHART_LINE "  Slope comparison");
    auto& q = r.probes[2];
    Line("h = " + Number(q.step) + "    Tolerance " + Number(r.settings.tolerance));
    bool valid = q.status == gc::Status::Agree || q.status == gc::Status::Different;
    const float u = ImGui::GetFontSize();
    int cols = ImGui::GetContentRegionAvail().x > 39 * u   ? 4
               : ImGui::GetContentRegionAvail().x > 17 * u ? 2
                                                           : 1;
    // Wrapped text cannot supply a natural width in a horizontally scrollable dock.
    if (ImGui::BeginTable("##measure", cols, ImGuiTableFlags_SizingStretchSame)) {
        auto metric = [](const char* label, const std::string& value, ImVec4 color) {
            ImGui::TableNextColumn();
            Line(label);
            Line(value, color);
        };
        metric("Backward", Number(r.backward), DebuggerAccentText());
        metric("Measured slope", Number(q.slope), DebuggerInfo());
        metric("Absolute error", valid ? Number(q.absolute, "%.3g") : "--", DebuggerBright());
        metric("Relative error", valid ? Number(q.relative, "%.3g") : "--", Color(q.status));
        ImGui::EndTable();
    }
    ImGui::Spacing();
    Plot(r);
    ImGui::Spacing();
    Line("Step size and relative error", DebuggerBright());
    int per = std::clamp(int(ImGui::GetContentRegionAvail().x / (6.5f * u)), 1, 5);
    if (ImGui::BeginTable("##sweep", per, ImGuiTableFlags_SizingStretchSame)) {
        for (auto& p : r.probes) {
            ImGui::TableNextColumn();
            ImGui::PushID(&p);
            auto tone = Color(p.status);
            if (ui::GhostButton(Number(p.step, "%.4g").c_str(), p.step >= 1e-12 && p.step <= 1,
                                "Choose a step between 1e-12 and 1.", &p == &q, ui::ButtonSize::Small,
                                &tone)) {
                settings.step = p.step;
                Again();
            }
            Hint(gc::Describe(p.status).first + "\nMeasured slope " + Number(p.slope));
            Line(p.status == gc::Status::Agree || p.status == gc::Status::Different
                     ? Number(p.relative, "%.2g")
                 : p.status == gc::Status::Flat     ? "Flat"
                 : p.status == gc::Status::Boundary ? "Boundary"
                 : p.status == gc::Status::Rounding ? "Rounding"
                                                    : "Invalid",
                 tone);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (ImGui::TreeNode("Calculation details")) {
        Pair("Loss at -h", Number(q.minus, "%.12g"));
        Pair("Original loss", Number(r.base, "%.12g"));
        Pair("Loss at +h", Number(q.plus, "%.12g"));
        Line("Measured slope = (loss at +h - loss at -h) / (2h). Relative error "
             "divides the absolute difference by the larger of 0.05 and the sum of "
             "both slope magnitudes.");
        ImGui::TreePop();
    }
    EndCard();
}
void StudioDebuggerPanel::GradientView::Path() {
    auto& r = result;
    BeginCard("##derivativePath");
    if (!r.complete || pending || stop) {
        Line("Run a check on a matching snapshot to inspect the path.");
        EndCard();
        return;
    }
    if (!r.risk.empty()) {
        CardHeading(ICON_FA_TABLE_CELLS "  Risk sets");
        Line("Breslow ties. Each event compares all fixed items at risk at its "
             "time. The denominator is the event count.");
        Pair("Fixed rows", to_string(r.risk.size()));
        Pair("Observed events",
             to_string(std::count_if(r.risk.begin(), r.risk.end(), [](auto& row) { return row.event; })));
        Pair("Cox loss", Number(r.base));
        if (ImGui::BeginTable("##risk", 4, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg |
                                              ImGuiTableFlags_SizingStretchSame,
                              ImVec2(0, ImGui::GetTextLineHeightWithSpacing() * 9))) {
            ImGui::TableSetupScrollFreeze(0, 1);
            for (auto key : {"Item", "Time", "Event", "At risk"})
                ImGui::TableSetupColumn(key);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < r.risk.size(); ++i) {
                auto& row = r.risk[i];
                ImGui::TableNextColumn();
                const bool prediction = settings.target == r.prediction;
                bool active = prediction && settings.offset == i;
                if (ImGui::Selectable(to_string(i + 1).c_str(), active,
                                      ImGuiSelectableFlags_SpanAllColumns)) {
                    if (!prediction)
                        Select(r.prediction, 3);
                    settings.offset = i;
                    if (settings.vector)
                        page = 3;
                    else
                        Again(3);
                }
                if (active && reveal) {
                    ImGui::SetScrollHereY(.5f);
                    reveal = false;
                }
                ImGui::TableNextColumn();
                Line(Number(row.time, "%.5g"));
                ImGui::TableNextColumn();
                Line(row.event ? "Yes" : "No");
                ImGui::TableNextColumn();
                Line(row.event ? to_string(row.at_risk) : "--");
            }
            ImGui::EndTable();
        }
    } else {
        CardHeading(ICON_FA_CODE_BRANCH "  Gradient contributions");
        Line(r.settings.target.label + "    " + (r.settings.vector ? "Seed 125" : Coordinate(r.settings)),
             DebuggerAccentText());
        for (const auto& b : r.heads) {
            ImGui::PushID(b.node);
            BeginCard("##branch");
            if (b.input.node >= 0) {
                if (ui::LinkButton(("Input " + to_string(b.input.pin) + "   " + ICON_FA_ARROW_RIGHT).c_str()))
                    Select(b.input, 2);
                Hint("Check only this consumer input and its downstream objective.");
            }
            Line(b.name + "   x " + Number(b.weight, "%.4g"),
                 b.included ? DebuggerBright() : DebuggerMuted());
            Line(b.included ? b.path : "Outside this path");
            Hint("Graph node IDs from the selected tensor to this loss.");
            Pair("Contribution", Number(b.contribution, "%+.6g"),
                 b.included ? DebuggerAccentText() : DebuggerFaint());
            EndCard();
            ImGui::PopID();
        }
        Pair("Weighted sum", Number(r.backward, "%+.7g"), DebuggerBright());
        Line("Each head uses mean cross-entropy. A head outside this path "
             "contributes zero to this derivative.");
        if (r.shared.node >= 0 && ui::LinkButton("Return to shared output"))
            Select(r.shared, 2);
        if (ImGui::TreeNode("Head losses and weights")) {
            for (auto& h : r.heads) {
                Line(h.name, DebuggerBright());
                Pair("Mean loss", Number(h.loss));
                Pair("Weight", Number(h.weight));
                Pair("Weighted loss", Number(h.loss * h.weight));
            }
            ImGui::TreePop();
        }
    }
    EndCard();
}

void StudioDebuggerPanel::GradientView::TensorMap() {
    auto& r = result;
    CardHeading(ICON_FA_TABLE_CELLS "  Tensor inspector");
    if (!r.complete || pending || stop) {
        Line("The selected derivative will appear after a successful baseline.");
        return;
    }
    const auto& t = settings.target;
    Line(t.label, DebuggerBright());
    const size_t count = r.gradient.size();
    Line(to_string(t.rows) + (t.kind == gc::Kind::Bias ? "" : " x " + to_string(t.cols)) +
         "    Select a gradient element");
    const auto u = ImGui::GetFontSize();
    int cols = std::clamp(int(ImGui::GetContentRegionAvail().x / u), 1, 16);
    const int pageSize = cols * 8;
    const size_t first = settings.offset / pageSize * pageSize;
    const auto a = ImGui::GetCursorScreenPos();
    const float side = std::min(1.6f * u, ImGui::GetContentRegionAvail().x / cols);
    auto* draw = ImGui::GetWindowDrawList();
    const size_t end = std::min(count, first + pageSize);
    for (size_t i = first; i < end; ++i) {
        const auto v = r.gradient[i];
        const float x = a.x + side * ((i - first) % cols), y = a.y + side * ((i - first) / cols);
        ImVec2 start(x, y), finish(x + side - 2, y + side - 2);
        auto color = !std::isfinite(v) ? DebuggerDanger() : v < 0 ? DebuggerInfo() : DebuggerWarning();
        float alpha =
            std::isfinite(v) ? float(.14 + .86 * std::sqrt(std::abs(v) / std::max(1e-30, r.range))) : 1.f;
        draw->AddRectFilled(start, finish, DebuggerU32(color, alpha), 2);
        if (i == settings.offset)
            draw->AddRect(start, finish, DebuggerU32(DebuggerBright()), 2, 0, 2);
        if (ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(start, finish)) {
            auto s = settings;
            s.offset = i;
            ImGui::SetTooltip("%s   %+.7g", Coordinate(s).c_str(), v);
            if (ImGui::IsMouseClicked(0) && i != settings.offset) {
                settings.offset = i;
                if (!settings.vector)
                    Again(3);
            }
        }
    }
    ImGui::Dummy({cols * side, side * ((end - first + cols - 1) / cols)});
    Line("Blue   Negative      Gold   Positive");
    Line("Offsets " + to_string(first) + " to " + to_string(end - 1) + " of " + to_string(count));
    int offset = int(settings.offset);
    if (ui::NumberField("##cell", &offset, 0, int(count) - 1, 1,
                        std::min(100.f, ImGui::GetContentRegionAvail().x * .5f), "Row-major element index")) {
        settings.offset = offset;
        if (!settings.vector)
            Again(3);
    }
    if (!pending) {
        Pair("Coordinate", Coordinate(settings), DebuggerAccentText());
        Pair("Saved value", Number(r.saved[settings.offset]));
        if (!settings.vector) {
            Pair("Probe center", Number(r.probe_origin));
            Hint("Recomputed value before adding or subtracting the step.");
        }
        Pair("Backward", Number(r.gradient[settings.offset]));
        Pair("Direction", Number(gc::Direction(settings, settings.offset)));
        if (settings.vector)
            Line("Changing the inspected cell keeps the seeded direction fixed.");
        if (!r.risk.empty() && t == r.prediction) {
            auto& item = r.risk[settings.offset];
            Pair("Event", item.event ? "Yes" : "No");
            Pair("Time", Number(item.time));
            Pair("Risk sets containing row", to_string(item.included));
            if (ui::LinkButton("Show in risk sets")) {
                reveal = true;
                page = 2;
            }
        }
        if (!columns && ui::LinkButton("View comparison"))
            page = 1;
    }
}
void StudioDebuggerPanel::GradientView::Setup(StudioDebuggerPanel& panel, bool ready, bool wide) {
    BeginCard("##target");
    CardHeading(ICON_FA_BULLSEYE "  Select a target");
    Line("Saved run");
    ImGui::SetNextItemWidth(-1);
    std::string change;
    if (ImGui::BeginCombo("##gradientRun", ShortRun(run).c_str())) {
        for (const auto& row : panel.training_run_rows_)
            if (row.training) {
                ImGui::PushID(row.run_id.c_str());
                if (ImGui::Selectable((ShortRun(row.run_id) + "   " + row.when).c_str(), row.run_id == run) &&
                    row.run_id != run)
                    change = row.run_id;
                Hint(row.title);
                ImGui::PopID();
            }
        ImGui::EndCombo();
    }
    Hint(run);
    if (!change.empty()) {
        Cancel();
        EndCard();
        panel.ShowTrainingRun(change);
        panel.replay_.check_gradient = true;
        return;
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##gradientEpoch", ("Epoch " + to_string(panel.replay_.epoch)).c_str())) {
        for (auto& c : panel.shown_training_captures_)
            if (c.epoch > 0 &&
                ImGui::Selectable(("Epoch " + to_string(c.epoch)).c_str(), panel.replay_.epoch == c.epoch) &&
                panel.replay_.epoch != c.epoch) {
                Cancel();
                result = {};
                panel.SeekReplayEpoch(c.epoch);
                ready = false;
            }
        ImGui::EndCombo();
    }
    if (!ready)
        Line(panel.layer_capture_loading_ ? "Opening snapshot..."
                                          : "Choose a saved epoch with complete layer tensors.");
    if (result.complete && !pending) {
        Line(ICON_FA_CIRCLE_CHECK "  " + to_string(result.calls) + " calls matched    " +
                 to_string(result.compared) + " values",
             DebuggerSuccess());
    }
    if (!result.choices.empty()) {
        Line("Check at");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##gradientTarget", settings.target.label.c_str())) {
            for (auto& t : result.choices) {
                bool selected = t == settings.target;
                if (ImGui::Selectable(t.label.c_str(), selected) && !selected)
                    Select(t, 0);
                if (selected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        Hint(settings.target.label);
        Line(to_string(settings.target.rows) + " x " + to_string(settings.target.cols) + "    Call 1");
        Line(settings.target.kind == gc::Kind::Output  ? "All downstream consumers"
             : settings.target.kind == gc::Kind::Input ? "Only this consumer input"
                                                       : "Shared across the fixed items");
        Line("Direction");
        int direction = settings.vector ? 1 : 0;
        const char* directions[] = {"One coordinate", "Unit vector"};
        SubViewSelector("##gradientDirection", directions, 2, &direction);
        if (bool(direction) != settings.vector) {
            settings.vector = direction != 0;
            Again(0);
        }
        if (settings.vector)
            Line("Fixed signs from seed 125");
        if (settings.target.cols)
            Line("Element " + Coordinate(settings), DebuggerAccentText());
        if (!wide && !panel.inspector_beside_workspace_ && ui::LinkButton("Inspect element"))
            page = 3;
    }
    EndCard();
    BeginCard("##numerical");
    CardHeading(ICON_FA_SCALE_BALANCED "  Numerical check");
    ui::NumberFieldOptions opt;
    opt.width = ImGui::GetContentRegionAvail().x;
    opt.min = 1e-12;
    opt.max = 1;
    opt.format = "%.9g";
    opt.hint = "Distance to each side of the saved point.";
    Line("Step size (h)");
    if (ui::NumberField("##step", &settings.step, opt))
        Again(0);
    opt.min = 0;
    opt.hint = "Maximum allowed relative error. The denominator floor is 0.05.";
    Line("Relative tolerance");
    if (ui::NumberField("##tolerance", &settings.tolerance, opt))
        Again(0);
    Line("Probe arithmetic");
    if (result.risk.empty()) {
        int ref = settings.reference ? 0 : 1;
        const char* options[] = {"Float64", "Float32"};
        SubViewSelector("##arithmetic", options, 2, &ref);
        if ((ref == 0) != settings.reference) {
            settings.reference = ref == 0;
            Again(0);
        }
    } else
        Line("Float32   Cox loss");
    if (stop) {
        Line("Checking saved values...");
        if (ui::SecondaryButton("Cancel")) {
            Cancel();
            result = {};
        }
    } else {
        if (ui::PrimaryButton(result.complete ? "Run again" : "Run check", ready,
                              "Choose a saved epoch first."))
            Again();
        SameLineIfFits(ui::ButtonWidth("Clear", ui::ButtonSize::Small));
        if (ui::SecondaryButton("Clear")) {
            Cancel();
            result = {};
            settings = {};
        }
        if (!wide && !result.error.empty() && ui::LinkButton("View result"))
            page = 1;
    }
    EndCard();
    if (ImGui::CollapsingHeader("Source and precision")) {
        Line(run);
        Line("Read-only fixed evaluation. Backward is recomputed in Float32. No "
             "training gradient, optimizer step or checkpoint is changed.");
        Line("Dense and ReLU with mean cross-entropy or a single Cox loss. The "
             "maximum baseline error allowed is 1e-5.");
        if (result.compared) {
            Pair("Compute", result.device);
            Pair("Baseline error", Number(result.peak));
            Pair("Read and evaluate", Number(result.elapsed_ms, "%.2f") + " ms");
            Pair("Snapshot", Number(result.snapshot_bytes / 1024., "%.1f") + " KiB");
            Pair("Numeric payload", Number(result.ValueBytes() / 1024., "%.1f") + " KiB");
            Pair("Debug reads", to_string(result.reads) + " / " + to_string(result.read_bytes) + " bytes");
        }
    }
}

void StudioDebuggerPanel::RenderGradientCheck(bool inspector) {
    auto& state = replay_.gradient;
    const auto device = GetSavedExecutionDeviceSelection();
    const auto revision = live_compile_ ? live_compile_->GraphRevision() : 0;
    const auto project = RunScope();
    if (state &&
        (state->capture != layer_capture_id_ || state->revision != revision || state->project != project ||
         state->run != shown_training_run_ || state->label != layer_capture_label_ ||
         !SameExecutionDeviceSelection(device, state->device)))
        state.reset();
    if (RecordingBusy()) {
        state.reset();
        Line("Let training or Local Debug finish before checking the saved "
             "evaluation.");
        return;
    }
    if (inspector) {
        if (state)
            state->TensorMap();
        else
            Line("Choose an epoch with a complete layer recording.");
        return;
    }
    if (!state) {
        state = std::make_shared<GradientView>();
        state->capture = layer_capture_id_;
        state->revision = revision;
        state->project = project;
        state->run = shown_training_run_;
        state->label = layer_capture_label_;
        state->device = device;
    }
    auto view = state;
    auto& v = *view;
    const bool ready = controlled_recipe && layer_capture_ && !layer_capture_loading_ &&
                       layer_capture_run_id_ == v.run && replay_.epoch > 0 &&
                       v.label == EpochCaptureLabel(replay_.epoch);
    if (v.pending && ready) {
        v.pending = false;
        auto stop = v.stop = std::make_shared<std::atomic_bool>(false);
        auto req = std::make_shared<controlled::Request>();
        req->recipe = controlled_recipe();
        req->run = v.run;
        req->label = v.label;
        const auto settings = v.settings;
        v.result = {};
        auto output = std::make_shared<gc::Result>();
        std::weak_ptr<GradientView> weak = state;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: gradient check",
            [stop, req, settings, output](LambdaTask&) { *output = gc::Read(*req, settings, *stop); },
            nullptr,
            [weak, stop, output](bool ok, const std::string&) {
                auto target = weak.lock();
                if (!target || *stop || target->stop != stop)
                    return;
                target->stop.reset();
                target->result =
                    ok ? std::move(*output) : gc::Result{"Could not finish the saved evaluation."};
                if (target->result.complete)
                    target->settings = target->result.settings;
                else
                    target->page = 1;
            });
    }
    const float u = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const bool embedded = !inspector_beside_workspace_ && width >= 73 * u;
    const bool wide = embedded || (inspector_beside_workspace_ && width >= 52 * u);
    v.columns = wide;
    if (!ready)
        v.page = 0;
    if (!wide) {
        const char* pages[] = {"Setup", "Result", "Path", "Tensor"};
        if (inspector_beside_workspace_ && v.page == 3)
            v.page = 1;
        SubViewSelector("##gradientTabs", pages, inspector_beside_workspace_ ? 3 : 4, &v.page);
    }
    ImGui::BeginChild("##gradientBody", ImVec2(0, 0));
    if (wide)
        ImGui::BeginChild("##controls", ImVec2(19 * u, 0));
    const int current = v.page;
    if (wide || current == 0)
        v.Setup(*this, ready, wide);
    if (wide) {
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("##detail", ImVec2(embedded ? -21 * u : 0, 0));
    }
    if (ready && view == state) {
        if (wide || current == 1)
            v.Outcome();
        if ((wide && v.result.complete && !v.stop && !v.pending) || (!wide && current == 2))
            v.Path();
        if (!wide && current == 3)
            v.TensorMap();
    }
    if (wide)
        ImGui::EndChild();
    if (embedded) {
        ImGui::SameLine();
        ImGui::BeginChild("##tensor", ImVec2(0, 0));
        v.TensorMap();
        ImGui::EndChild();
    }
    ImGui::EndChild();
}
} // namespace cyxwiz
