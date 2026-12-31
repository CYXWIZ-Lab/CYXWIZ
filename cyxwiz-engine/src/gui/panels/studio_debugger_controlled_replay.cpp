#include "studio_debugger_panel.h"
#include "studio_debugger_regression.h"
#include "studio_debugger_widgets.h"
#include "studio_tensor_page.h"
#include "../ui_widgets.h"
#include "../../core/studio_controlled_replay.h"
#include "../../core/execution_device_preferences.h"
#include "../../core/live_graph_compile.h"
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace cr = controlled;
namespace {
using std::to_string;
void Note(const std::string& text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Hint(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", text);
}
std::string Num(double v, const char* format = "%.4f") {
    char s[64];
    std::snprintf(s, sizeof s, format, v);
    return s;
}
void Fact(const char* label, const std::string& value, ImVec4 color = DebuggerBright()) {
    Note(label);
    RightAlignOnLine(ImGui::CalcTextSize(value.c_str()).x);
    Note(value, color);
}
std::string Name(const cr::Call& c) {
    return c.name + " #" + to_string(c.node);
}
std::string Short(const std::string& id) {
    return id.size() > 6 ? "#" + id.substr(id.size() - 6) : id;
}
bool Pick(const char* id, const std::vector<std::string>& names, int& index) {
    if (names.empty())
        return false;
    index = std::clamp(index, 0, int(names.size()) - 1);
    ImGui::SetNextItemWidth(-1);
    bool changed = false;
    if (ImGui::BeginCombo(id, names[index].c_str())) {
        for (int i = 0; i < int(names.size()); ++i) {
            ImGui::PushID(i);
            if (ImGui::Selectable(names[i].c_str(), i == index)) {
                changed = index != i;
                index = i;
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    return changed;
}
double Total(const cr::Result& r, bool trial) {
    double sum = 0;
    for (auto& h : r.heads)
        sum += (trial ? h.trial : h.base).Contribution();
    return sum;
}
} // namespace

struct StudioDebuggerPanel::ControlledView {
    cr::Result result;
    std::shared_ptr<regression::View> tests = std::make_shared<regression::View>();
    int page = 0, mode = 0, selected = 0, call = 0, port = 1, offset = 0, item = 1, head = 0;
    int class_start = 0;
    bool inspect = false;
    float weight = 0;
    std::string reference;
    std::optional<PendingExecutionDeviceSelection> device;
    uint64_t revision = 0, capture = 0;
    std::string project;
    std::shared_ptr<std::atomic_bool> stop;
    ~ControlledView() { Cancel(); }
    void Cancel() {
        if (stop)
            *stop = true;
        stop.reset();
    }
    void Clear() {
        Cancel();
        tests->Close();
        tests->choices = {};
        result.applied = false;
        result.error.clear();
        for (auto& c : result.path) {
            c.changed = false;
            c.trial_in = std::vector<float>{};
            c.trial_out = std::vector<float>{};
        }
        for (auto& h : result.heads)
            h.trial = {};
    }
    void Jump() {
        if (!result.mismatch)
            return;
        const auto d = *result.mismatch;
        page = 1;
        call = d.call;
        port = d.output ? 1 : 0;
        offset = int(d.offset);
        inspect = true;
    }
    void Inspector();
    void Path();
    void Predictions();
    void Loss();
    void Summary();
    cr::Edit Choices(const std::vector<training_snapshots::RunRow>& runs, const std::string& current);
};

cr::Edit StudioDebuggerPanel::ControlledView::Choices(const std::vector<training_snapshots::RunRow>& runs,
                                                      const std::string& current) {
    if (Pick("##experiment", {"Mask a branch", "Change a loss weight", "Replace an activation"}, mode)) {
        Clear();
        selected = 0;
    }
    if (mode == 1) {
        Note("Loss to reweight");
        std::vector<std::string> names;
        for (auto& h : result.heads)
            names.push_back(h.name + " #" + to_string(h.node));
        if (Pick("##loss", names, selected))
            Clear();
        const auto& h = result.heads[selected];
        Note("New weight    Recorded " + Num(h.base.weight, "%.6g"));
        ui::NumberFieldOptions opt;
        opt.min = 0;
        opt.max = std::numeric_limits<float>::max();
        opt.format = "%.6g";
        opt.hint = "Only the contribution to total loss changes.";
        opt.width = std::min(150.f, ImGui::GetContentRegionAvail().x);
        if (ui::NumberField("##weight", &weight, opt))
            Clear();
        Note("Zero removes this contribution. Predictions stay fixed.");
        return {cr::Mode::Weight, h.node, -1, weight};
    }
    std::vector<int> choices;
    std::vector<std::string> names;
    for (int i = 0; i < int(result.path.size()); ++i) {
        const auto& c = result.path[i];
        if (mode == 0 ? c.branch : c.relu) {
            choices.push_back(i);
            names.push_back(c.name + (mode == 0 ? "   IN " : "   OUT ") + to_string(mode == 0 ? c.in : c.out));
        }
    }
    if (choices.empty()) {
        Note(mode == 0 ? "No shared branch. Try a loss weight." : "No separate ReLU output was captured.");
        return {};
    }
    Note(mode == 0 ? "Input to zero" : "Output to replace");
    if (Pick("##pin", names, selected))
        Clear();
    const auto& c = result.path[choices[selected]];
    if (mode == 0) {
        Note("Zero the signal from " + Name(result.path[c.parent]) +
             " on this input only. Keep biases and sibling paths.");
        return {cr::Mode::Mask, c.node, c.in};
    }
    Note("Reference run at the same epoch");
    names = {"Choose another recording"};
    std::vector<std::string> ids{""};
    int index = 0;
    for (const auto& run : runs)
        if (run.training && run.run_id != current) {
            if (reference == run.run_id)
                index = int(ids.size());
            ids.push_back(run.run_id);
            names.push_back(Short(run.run_id) + "   " + run.when);
        }
    if (Pick("##reference", names, index)) {
        Clear();
        reference = ids[index];
    }
    Note("Checks project, calls, pins, ordered items, parameters and both baselines before substitution.");
    if (!index)
        return {};
    return {cr::Mode::Replace, c.node, c.out};
}

void StudioDebuggerPanel::ControlledView::Inspector() {
    auto& r = result;
    if (call < 0 || call >= int(r.path.size()) || (!r.verified && !r.mismatch)) {
        Note("Check the baseline to inspect a recorded tensor.");
        return;
    }
    const auto& c = r.path[call];
    Note(Name(c), DebuggerBright());
    Note("Call 1    IN " + to_string(c.in) + "    OUT " + to_string(c.out));
    const char* const roles[] = {"Input", "Output"};
    const int old = port;
    SubViewSelector("##port", roles, 2, &port);
    if (old != port)
        offset = 0;
    const auto& saved = port ? c.saved_out : c.saved_in;
    const auto& base = port ? c.output : c.input;
    const auto& trial = r.applied && c.changed ? (port ? c.trial_out : c.trial_in) : base;
    if (saved.empty() || r.targets.empty() || base.size() != saved.size() || trial.size() != saved.size())
        return;
    const size_t width = saved.size() / r.targets.size();
    offset = std::clamp(offset, 0, int(saved.size()) - 1);
    Note("Offset   " + to_string(r.targets.size()) + " x " + to_string(width) + "   (zero-based)");
    ui::NumberField("##offset", &offset, 0, int(saved.size()) - 1, 1, 94.f, "Row-major index within this pin");
    offset = std::clamp(offset, 0, int(saved.size()) - 1);
    const bool failed = r.mismatch && r.mismatch->call == call && r.mismatch->output == bool(port) &&
                        r.mismatch->offset == size_t(offset);
    const auto coord = studio_page::Coordinates({r.targets.size(), width}, offset);
    Note("Item " + to_string(1 + offset / width) + "   " + coord, DebuggerAccentText());
    Fact("Saved", Num(saved[offset], "%.9g"));
    Fact("Baseline", Num(base[offset], "%.9g"));
    if (r.applied) {
        Fact("Trial", Num(trial[offset], "%.9g"), DebuggerAccentText());
        Fact("Change", Num(double(trial[offset]) - base[offset], "%+.9g"));
    } else {
        Fact("Absolute error", Num(std::abs(double(base[offset]) - saved[offset]), "%.9g"),
             failed ? DebuggerDanger() : DebuggerBright());
        Fact("Allowed", Num(cr::kTolerance, "%.2g"));
    }
    if (r.mismatch && !failed && ui::SecondaryButton("First mismatch"))
        Jump();
    if (r.verified && ui::LinkButton("Show this item in results")) {
        item = int(1 + offset / width);
        page = 2;
        inspect = false;
    }
}

void StudioDebuggerPanel::ControlledView::Path() {
    auto& r = result;
    CardHeading("Evaluation path");
    if (r.path.empty()) {
        Note("Verify a snapshot, then try one change on its fixed items.");
        Note("Use a Dense and ReLU classifier with mean cross-entropy. Keep activations and parameters in Layer "
             "capture.");
        return;
    }
    const int n = int(r.path.size()), total = n + int(r.heads.size());
    std::vector<int> depth(total);
    std::vector<float> lane(total);
    int columns = 1;
    for (int i = 0; i < n; ++i) {
        if (r.path[i].parent >= 0)
            depth[i] = depth[r.path[i].parent] + 1;
        columns = std::max(columns, depth[i] + 1);
    }
    // A source sits midway between its first and last consumer. Each loss owns a lane.
    for (int i = n; i < total; ++i) {
        depth[i] = columns;
        lane[i] = float(i - n);
    }
    const auto parent = [&](int i) { return i < n ? r.path[i].parent : r.heads[i - n].source; };
    for (int i = n - 1; i >= 0; --i) {
        float lo = float(total), hi = -1;
        for (int j = i + 1; j < total; ++j)
            if (parent(j) == i) {
                lo = std::min(lo, lane[j]);
                hi = std::max(hi, lane[j]);
            }
        if (hi >= 0)
            lane[i] = (lo + hi) * .5f;
    }
    const float u = ImGui::GetFontSize(), gap = u * 1.1f, h = u * 4.2f;
    const float avail = ImGui::GetContentRegionAvail().x;
    const bool diagram = r.verified && avail >= (columns + 1) * u * 7.2f && total <= 32;
    auto choose = [&](int i) {
        if (i < n) {
            call = i;
            offset = 0;
        } else {
            head = i - n;
            page = 2;
            class_start = 0;
            inspect = false;
        }
    };
    auto status = [&](int i) -> const char* {
        if (!r.verified)
            return "Recorded";
        if (!r.applied)
            return "Baseline";
        if (i >= n) {
            const auto& b = r.heads[i - n];
            if (b.base.weight != b.trial.weight)
                return "Reweighted";
            return r.path[b.source].changed ? "Recomputed" : "Reused";
        }
        const auto& c = r.path[i];
        if (!c.changed)
            return "Reused";
        if (c.parent >= 0 && r.path[c.parent].changed)
            return "Recomputed";
        return mode == 0 ? "Zero input" : "Replaced";
    };
    if (diagram) {
        const auto origin = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        const bool showTotal = avail >= (columns + 2) * u * 7.2f;
        const float step = (avail + gap) / (columns + (showTotal ? 2 : 1)), w = step - gap;
        const auto at = [&](int i) { return ImVec2(origin.x + depth[i] * step, origin.y + lane[i] * (h + gap)); };
        ImGui::Dummy({avail, (h + gap) * r.heads.size() - gap});
        const auto end = ImGui::GetCursorScreenPos();
        for (int i = 0; i < total; ++i) {
            const int p = parent(i);
            if (p < 0)
                continue;
            const auto a = at(p), b = at(i);
            const float mid = a.x + w + gap * .5f;
            const ImVec2 points[] = {
                {a.x + w, a.y + h * .5f}, {mid, a.y + h * .5f}, {mid, b.y + h * .5f}, {b.x, b.y + h * .5f}};
            for (int k = 0; k < 3; ++k)
                draw->AddLine(points[k], points[k + 1], DebuggerU32(DebuggerMuted()), 1.5f);
        }
        for (int i = 0; i < total; ++i) {
            const auto a = at(i);
            const ImVec2 b{a.x + w, a.y + h};
            const auto label =
                i < n ? Name(r.path[i]) : r.heads[i - n].name + " #" + to_string(r.heads[i - n].node);
            ImGui::SetCursorScreenPos(a);
            ImGui::PushID(i);
            if (ImGui::InvisibleButton("##call", {w, h}))
                choose(i);
            const bool on = i == call || ImGui::IsItemHovered();
            Hint(label.c_str());
            ImGui::PopID();
            const bool changed = r.applied && (i < n ? r.path[i].changed : std::string(status(i)) != "Reused");
            draw->AddRectFilled(a, b, DebuggerU32(on ? DebuggerAccent() : DebuggerInputBg(), on ? .28f : 1.f),
                                5.f);
            draw->AddRect(a, b, DebuggerU32(on || changed ? DebuggerAccentText() : DebuggerBorder()), 5.f);
            draw->PushClipRect(a, b, true);
            const int node = i < n ? r.path[i].node : r.heads[i - n].node;
            auto shortName = i < n ? r.path[i].name : r.heads[i - n].name;
            auto title = shortName + " #" + to_string(node);
            if (ImGui::CalcTextSize(title.c_str()).x > w - 14) {
                const auto sep = shortName.find(':');
                if (sep != std::string::npos)
                    shortName.resize(sep);
                title = shortName + " #" + to_string(node);
                if (ImGui::CalcTextSize(title.c_str()).x > w - 14)
                    title = "Node #" + to_string(node);
            }
            draw->AddText({a.x + 6, a.y + 4}, DebuggerU32(DebuggerMuted()), title.c_str());
            draw->AddText({a.x + 6, a.y + u * 1.5f}, DebuggerU32(DebuggerBright()),
                          i >= n           ? "Loss"
                          : r.path[i].relu ? "ReLU"
                                           : "Dense");
            draw->AddText({a.x + 6, a.y + u * 2.75f},
                          DebuggerU32(changed ? DebuggerAccentText() : DebuggerMuted()), status(i));
            draw->PopClipRect();
        }
        if (showTotal) {
            const ImVec2 a{origin.x + (columns + 1) * step, origin.y + (r.heads.size() - 1) * (h + gap) * .5f};
            const float x = a.x - gap * .5f;
            for (int i = n; i < total; ++i) {
                const float y = at(i).y + h * .5f;
                draw->AddLine({a.x - gap, y}, {x, y}, DebuggerU32(DebuggerMuted()), 1.5f);
                draw->AddLine({x, y}, {x, a.y + h * .5f}, DebuggerU32(DebuggerMuted()), 1.5f);
            }
            draw->AddLine({x, a.y + h * .5f}, {a.x, a.y + h * .5f}, DebuggerU32(DebuggerMuted()), 1.5f);
            draw->AddRectFilled(a, {a.x + w, a.y + h}, DebuggerU32(DebuggerInputBg()), 5.f);
            draw->AddRect(a, {a.x + w, a.y + h}, DebuggerU32(DebuggerAccentText()), 5.f);
            draw->AddText({a.x + 6, a.y + 4}, DebuggerU32(DebuggerMuted()), "Weighted");
            draw->AddText({a.x + 6, a.y + u * 1.5f}, DebuggerU32(DebuggerBright()), "Total loss");
            draw->AddText({a.x + 6, a.y + u * 2.75f}, DebuggerU32(DebuggerAccentText()),
                          Num(Total(r, r.applied), "%.6g").c_str());
        }
        ImGui::SetCursorScreenPos(end);
    } else {
        for (int i = 0; i < total; ++i) {
            ImGui::PushID(i);
            auto label = i < n ? Name(r.path[i]) : r.heads[i - n].name + " #" + to_string(r.heads[i - n].node);
            if (ImGui::Selectable(label.c_str(), call == i))
                choose(i);
            Hint(label.c_str());
            Note((parent(i) < 0 ? "Fixed input" : "From #" + to_string(r.path[parent(i)].node)) + "   " +
                 status(i));
            ImGui::PopID();
        }
    }
    if (call >= int(r.path.size()))
        call = 0;
    const auto& c = r.path[call];
    Note(Name(c) + "   IN " + to_string(c.in) + "   OUT " + to_string(c.out), DebuggerBright());
    if (r.verified || r.mismatch) {
        if (ui::SecondaryButton(inspect ? "Hide values" : "Inspect values"))
            inspect = !inspect;
        if (inspect)
            Inspector();
    }
}

void StudioDebuggerPanel::ControlledView::Summary() {
    const auto& r = result;
    if (!r.verified)
        return;
    if (!r.applied) {
        Fact("Baseline loss", Num(Total(r, false)));
        Note("Fixed evaluation only. Choose one change and run the experiment.");
        return;
    }
    Fact("Total loss change", Num(Total(r, true) - Total(r, false), "%+.5g"), DebuggerAccentText());
    for (const auto& h : r.heads) {
        size_t flips = 0;
        for (size_t i = 0; i < r.targets.size(); ++i)
            flips += h.base.prediction[i] != h.trial.prediction[i];
        Note(h.name + "    " + to_string(flips) + " of " + to_string(r.targets.size()) + " predictions changed.",
             DebuggerBright());
    }
}

void StudioDebuggerPanel::ControlledView::Predictions() {
    auto& r = result;
    CardHeading("Predictions");
    std::vector<std::string> names;
    for (const auto& h : r.heads)
        names.push_back(h.name + " #" + to_string(h.node));
    if (Pick("##head", names, head))
        class_start = 0;
    const auto& h = r.heads[head];
    const int rows = int(r.targets.size()), classes = int(h.base.probability.size()) / rows;
    item = std::clamp(item, 1, rows);
    Note(r.applied ? "Class    Baseline to trial" : "Predicted class");
    if (rows <= 16 && classes <= 100) {
        const int perLine =
            std::clamp(int(ImGui::GetContentRegionAvail().x / (ImGui::GetFontSize() * 3.55f)), 1, rows);
        const int lines = (rows + perLine - 1) / perLine;
        const int cols = (rows + lines - 1) / lines;
        const float w = (ImGui::GetContentRegionAvail().x + 4) / cols - 5;
        for (int i = 0; i < rows; ++i) {
            ImGui::PushID(i);
            std::string line = "Item " + to_string(i + 1) + "\n" + to_string(h.base.prediction[i]);
            if (r.applied)
                line += " -> " + to_string(h.trial.prediction[i]);
            if (i % cols)
                ImGui::SameLine(0, 4);
            if (ImGui::Selectable(line.c_str(), item == i + 1, 0, {w, ImGui::GetTextLineHeight() * 2 + 4}))
                item = i + 1;
            ImGui::PopID();
        }
    } else {
        ui::NumberField("##item", &item, 1, rows, 1, 86.f, "Fixed evaluation item");
        Note(to_string(h.base.prediction[item - 1]) +
             (r.applied ? " to " + to_string(h.trial.prediction[item - 1]) : ""));
    }
    const int target = r.targets[item - 1], begin = (item - 1) * classes;
    Note("Item " + to_string(item) + "    Target " + to_string(target), DebuggerBright());
    if (classes > 10) {
        Note("First class to show");
        ui::NumberField("##class", &class_start, 0, classes - 1, 1, 88.f, "Show up to ten classes");
        SameLineIfFits(94);
        if (ui::SecondaryButton("Target"))
            class_start = target;
    }
    const float u = ImGui::GetFontSize();
    for (int k = class_start; k < std::min(classes, class_start + 10); ++k) {
        const float p = h.base.probability[begin + k];
        const float q = r.applied ? h.trial.probability[begin + k] : 0;
        ImGui::TextColored(k == target ? DebuggerSuccess() : DebuggerText(), "%s%d", k == target ? "* " : "", k);
        ImGui::SameLine(4 * u);
        const float width = std::max(2.f, ImGui::GetContentRegionAvail().x - (r.applied ? 8.4f : 4.7f) * u);
        const auto a = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(a, {a.x + width, a.y + u}, DebuggerU32(DebuggerInputBg()), 3);
        draw->AddRectFilled(a, {a.x + p * width, a.y + u * .42f}, DebuggerU32(DebuggerMuted()), 2);
        if (r.applied)
            draw->AddRectFilled({a.x, a.y + u * .55f}, {a.x + q * width, a.y + u},
                                DebuggerU32(DebuggerAccentText()), 2);
        ImGui::Dummy({width, u});
        ImGui::SameLine();
        ImGui::Text("%.1f%%", 100 * p);
        if (r.applied) {
            ImGui::SameLine();
            ImGui::TextColored(DebuggerAccentText(), "%.1f%%", 100 * q);
        }
    }
    if (r.applied)
        Fact("Target change",
             Num((h.trial.probability[begin + target] - h.base.probability[begin + target]) * 100, "%+.2f") +
                 " pp");
    Hint("Change in probability of the correct class, in percentage points.");
}

void StudioDebuggerPanel::ControlledView::Loss() {
    auto& r = result;
    CardHeading("Weighted loss");
    Note("All " + to_string(r.targets.size()) + " fixed items");
    // Size the numeric columns from the actual formatted values. Leave enough
    // room for the head name, or stack the facts in a narrow dock.
    float valueWidth = ImGui::CalcTextSize("Baseline").x;
    auto measure = [&](double a, double b) {
        valueWidth = std::max(valueWidth, ImGui::CalcTextSize(Num(a).c_str()).x);
        if (r.applied) {
            valueWidth = std::max(valueWidth, ImGui::CalcTextSize(Num(b).c_str()).x);
            valueWidth = std::max(valueWidth, ImGui::CalcTextSize(Num(b - a, "%+.4f").c_str()).x);
        }
    };
    for (const auto& h : r.heads)
        measure(h.base.Contribution(), h.trial.Contribution());
    measure(Total(r, false), Total(r, true));
    valueWidth += 6;
    const bool compact =
        ImGui::GetContentRegionAvail().x <
        (r.applied ? 3 : 1) * (valueWidth + 2 * ImGui::GetStyle().CellPadding.x) + 9 * ImGui::GetFontSize();
    auto row = [&](const std::string& label, double before, double after) {
        if (compact) {
            Note(label, DebuggerBright());
            Fact("Baseline", Num(before));
            if (r.applied) {
                Fact("Trial", Num(after));
                Fact("Change", Num(after - before, "%+.4f"), DebuggerAccentText());
            }
        } else {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            Note(label, DebuggerBright());
            ImGui::TableNextColumn();
            Note(Num(before), DebuggerText());
            if (r.applied) {
                ImGui::TableNextColumn();
                Note(Num(after), DebuggerText());
                ImGui::TableNextColumn();
                Note(Num(after - before, "%+.4f"), DebuggerAccentText());
            }
        }
    };
    if (compact || ImGui::BeginTable("##contributions", r.applied ? 4 : 2, ImGuiTableFlags_RowBg)) {
        if (!compact) {
            ImGui::TableSetupColumn("Head", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Baseline", ImGuiTableColumnFlags_WidthFixed, valueWidth);
            if (r.applied) {
                ImGui::TableSetupColumn("Trial", ImGuiTableColumnFlags_WidthFixed, valueWidth);
                ImGui::TableSetupColumn("Change", ImGuiTableColumnFlags_WidthFixed, valueWidth);
            }
            ImGui::TableHeadersRow();
        }
        for (auto& h : r.heads) {
            auto label = h.name + "\nx " + Num(h.base.weight, "%.5g");
            if (r.applied && h.base.weight != h.trial.weight)
                label += " to " + Num(h.trial.weight, "%.5g");
            row(label, h.base.Contribution(), h.trial.Contribution());
        }
        row("Total", Total(r, false), Total(r, true));
        if (!compact)
            ImGui::EndTable();
    }
    if (ImGui::CollapsingHeader("How the total is calculated")) {
        Note("Mean cross-entropy per head times its weight, summed across heads. Picking an item only changes the "
             "prediction view.");
        for (auto& h : r.heads) {
            const auto& s = r.applied ? h.trial : h.base;
            Note(h.name + "    " + Num(s.mean) + " x " + Num(s.weight, "%.5g") + " = " + Num(s.Contribution()));
        }
    }
}

void StudioDebuggerPanel::RenderControlledReplay(bool inspector) {
    auto& state = replay_.controlled;
    const auto device = GetSavedExecutionDeviceSelection();
    const auto revision = live_compile_ ? live_compile_->GraphRevision() : 0;
    const auto project = RunScope();
    if (state && (state->capture != layer_capture_id_ || state->revision != revision ||
                  state->project != project || !SameExecutionDeviceSelection(device, state->device)))
        state.reset();
    if (RecordingBusy()) {
        state.reset();
        Note("Let training or Local Debug finish before testing the saved evaluation.");
        return;
    }
    if (inspector) {
        CardHeading("Controlled replay");
        if (state && state->tests->test)
            Note("The regression test and its reviewed contents are in the replay panel.");
        else if (state)
            state->Inspector();
        else
            Note("Choose a saved epoch and verify its baseline.");
        return;
    }
    if (!state) {
        state = std::make_shared<ControlledView>();
        state->capture = layer_capture_id_;
        state->device = device;
        state->revision = revision;
        state->project = project;
    }
    auto& v = *state;
    auto& r = v.result;
    if (v.tests->test) {
        if (v.tests->Draw(shown_training_run_, controlled_recipe)) v.tests->Close();
        return;
    }
    auto dispatch = [&](cr::Edit edit) {
        v.Cancel();
        v.tests->Close();
        v.tests->choices = {};
        auto stop = v.stop = std::make_shared<std::atomic_bool>(false);
        auto req = std::make_shared<cr::Request>();
        req->recipe = controlled_recipe();
        req->run = shown_training_run_;
        req->label = layer_capture_label_;
        req->reference_run = v.reference;
        req->reference_label = req->label;
        req->edit = edit;
        if (edit.mode == cr::Mode::Verify) {
            r = {};
            v.page = v.head = v.selected = v.call = v.offset = v.class_start = 0;
            v.inspect = false;
        } else {
            r.applied = false;
            r.error.clear();
        }
        auto result = std::make_shared<cr::Result>();
        auto candidates = std::make_shared<regression::Choices>();
        std::weak_ptr<ControlledView> weak = state;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: controlled replay",
            [stop, req, result, candidates, epoch = replay_.epoch](LambdaTask&) {
                *result = cr::Read(*req, *stop);
                if (!*stop && result->applied) {
                    try {
                        *candidates = regression::Describe(*req, *result, epoch);
                    } catch (...) {
                        candidates->reason = "The experiment completed but its calls could not be bound to a test.";
                    }
                }
            }, nullptr,
            [weak, stop, result, edit, candidates](bool ok, const std::string&) {
                auto view = weak.lock();
                if (!view || *stop || view->stop != stop)
                    return;
                view->stop.reset();
                auto& out = view->result;
                if (!ok) {
                    out = cr::Result{"Could not finish the saved evaluation."};
                    return;
                }
                out = std::move(*result);
                view->tests->choices = std::move(*candidates);
                view->call = view->head = view->offset = view->class_start = 0;
                view->inspect = false;
                view->page = out.applied ? 2 : 0;
                if (out.applied) {
                    for (int i = 0; i < int(out.path.size()); ++i)
                        if (out.path[i].node == edit.node)
                            view->call = i;
                    for (int i = 0; i < int(out.heads.size()); ++i)
                        if (out.heads[i].node == edit.node || out.path[out.heads[i].source].changed) {
                            view->head = i;
                            break;
                        }
                }
            });
    };
    const float u = ImGui::GetFontSize();
    const bool wide = ImGui::GetContentRegionAvail().x >= 59 * u;
    const bool ready = controlled_recipe && layer_capture_ && !layer_capture_loading_ &&
                       layer_capture_run_id_ == shown_training_run_ && replay_.epoch > 0 &&
                       layer_capture_label_ == EpochCaptureLabel(replay_.epoch);
    if (!wide) {
        const char* const pages[] = {"Setup", "Path", "Results"};
        if (!r.verified && v.page == 2)
            v.page = 0;
        SubViewSelector("##stage", pages, r.verified ? 3 : 2, &v.page);
        if (r.mismatch && v.page != 0 && ui::SecondaryButton("First mismatch"))
            v.Jump();
    }
    ImGui::BeginChild("##controlledBody", ImVec2(0, 0));
    if (wide)
        ImGui::BeginChild("##controls", ImVec2(18.8f * u, 0));
    if (wide || v.page == 0) {
        BeginCard("##baseline");
        CardHeading("1   Verify baseline");
        Note("Fixed evaluation    " + Short(shown_training_run_));
        Hint(shown_training_run_.c_str());
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##epoch", ("Epoch " + to_string(replay_.epoch)).c_str())) {
            for (const auto& e : shown_training_captures_)
                if (e.epoch > 0 &&
                    ImGui::Selectable(("Epoch " + to_string(e.epoch)).c_str(), replay_.epoch == e.epoch)) {
                    v.Clear();
                    r = {};
                    SeekReplayEpoch(e.epoch);
                }
            ImGui::EndCombo();
        }
        if (!ready)
            Note(layer_capture_loading_ ? "Opening snapshot..." : "Choose a saved epoch with layer tensors.");
        if (r.verified || r.mismatch) {
            Note(r.verified ? "Matched    " + to_string(r.path.size()) + " calls" : "Baseline mismatch",
                 r.verified ? DebuggerSuccess() : DebuggerDanger());
            Fact("Values checked", to_string(r.compared));
            Fact("Max. absolute error", Num(r.peak, "%.3g"));
            Fact("Allowed error", Num(cr::kTolerance, "%.2g"));
        }
        if (r.mismatch) {
            const auto d = *r.mismatch;
            const auto& c = r.path[d.call];
            const size_t count = d.output ? c.output.size() : c.input.size();
            Note(Name(c) + (d.output ? "   OUT " : "   IN ") + to_string(d.output ? c.out : c.in),
                 DebuggerWarning());
            Note("Offset " + to_string(d.offset) + "   " +
                 studio_page::Coordinates({r.targets.size(), count / r.targets.size()}, d.offset));
            if (ui::SecondaryButton("Inspect mismatch"))
                v.Jump();
        }
        if (!r.verified && !r.error.empty())
            Note(r.error, DebuggerWarning());
        if (v.stop) {
            Note("Checking saved values...");
            if (ui::SecondaryButton("Cancel"))
                v.Cancel();
        } else if (ui::SecondaryButton(r.compared ? "Recheck baseline" : "Verify baseline",
                                       ready && !layer_capture_loading_, "Wait for a saved evaluation snapshot.",
                                       ui::ButtonSize::Regular, -1))
            dispatch({});
        Hint("Recompute every recorded input and output with the original weights before testing a change.");
        if (!v.stop && ui::SecondaryButton("Open saved test", true, nullptr, ui::ButtonSize::Regular, -1))
            v.tests->Open(true);
        Hint("Reopen the last reviewed regression test. Local tests need the original run.");
        if (!v.tests->message.empty() && !v.tests->test)
            Note(v.tests->message, DebuggerWarning());
        EndCard();
        if (r.verified) {
            BeginCard("##change");
            CardHeading("2   Change one thing");
            ImGui::BeginDisabled(bool(v.stop));
            auto edit = v.Choices(training_run_rows_, shown_training_run_);
            if (!r.error.empty())
                Note(r.error, DebuggerWarning());
            if (ui::PrimaryButton(r.applied ? "Run again" : "Run experiment",
                                  edit.mode != cr::Mode::Verify && ready, "Pick an available change first."))
                dispatch(edit);
            Hint("Test this change on private copies. No training step or checkpoint update.");
            SameLineIfFits(70.f);
            if (ui::SecondaryButton("Clear", r.applied || !r.error.empty()))
                v.Clear();
            ImGui::EndDisabled();
            EndCard();
        }
        if (ImGui::CollapsingHeader("Recording details")) {
            Note(shown_training_run_);
            Note("Read only. Dense and ReLU calls with mean cross-entropy. Fixed items can differ from "
                 "validation.");
            if (r.compared) {
                Fact("Compute", r.device);
                Fact("Read and evaluate", Num(r.elapsed_ms, "%.2f") + " ms");
                Fact("Snapshot tensors", Num(r.snapshot_bytes / 1024., "%.1f") + " KiB");
                Fact("Result values", Num(r.ValueBytes() / 1024., "%.1f") + " KiB");
            }
        }
    }
    if (wide) {
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("##outcome", ImVec2(0, 0));
    }
    if (r.verified && (wide || v.page != 1)) {
        BeginCard("##summary");
        v.Summary();
        if (r.applied && !v.stop && ready) {
            const auto& choices = v.tests->choices;
            if (ui::SecondaryButton("Create regression test", !choices.tests.empty(), choices.reason.c_str(),
                                    ui::ButtonSize::Regular, -1))
                v.tests->Open(false);
            if (!choices.reason.empty()) Note(choices.reason, DebuggerMuted());
            Hint("Keep this exact experiment as a repeatable check. Review its contents before saving.");
        }
        EndCard();
    }
    if (wide || v.page == 1) {
        BeginCard("##path");
        v.Path();
        EndCard();
    }
    if (r.verified && (wide || v.page == 2)) {
        const bool pair = ImGui::GetContentRegionAvail().x >= 54 * u && ImGui::BeginTable("##panes", 2);
        if (pair)
            ImGui::TableNextColumn();
        BeginCard("##prediction");
        v.Predictions();
        EndCard();
        if (pair)
            ImGui::TableNextColumn();
        BeginCard("##loss");
        v.Loss();
        EndCard();
        if (pair)
            ImGui::EndTable();
    }
    if (wide)
        ImGui::EndChild();
    ImGui::EndChild();
}
} // namespace cyxwiz
