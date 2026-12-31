#include "studio_debugger_regression.h"
#include "../../core/async_task_manager.h"
#include "../ui_widgets.h"
#include "studio_debugger_widgets.h"
#include <cstdio>
namespace cyxwiz::regression {
View::~View() { Close(); }
void View::Close() {
    if (stop) *stop = true;
    stop.reset();
    test.reset();
    report.reset();
    expanded = reviewed = false;
    preview.clear();
    message.clear();
}
void View::Invalidate() {
    reviewed = false;
    report.reset();
    message.clear();
    result = 0;
    preview = Encode(*test, true);
}
void View::Open(bool saved) {
    auto stored = saved ? Load(LastTest()) : std::optional<Definition>{};
    if (saved && !stored) {
        message = "No valid saved regression test. Create one from an applied experiment.";
        return;
    }
    Close();
    choice = mode = 0;
    if (saved) {
        test = std::move(stored);
        mode = test->Local() ? 1 : 0;
        choice = -1;
    } else if (!choices.tests.empty()) {
        test = Portable(choices.tests.front());
    }
    if (test) Invalidate();
}

namespace {
using std::to_string;
void Text(const std::string& text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    // Allow for the last glyph and trailing space ImGui counts at a wrapped line break.
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x - ImGui::GetFontSize());
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
}
std::string Num(double value) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.9g", value);
    return buf;
}
void Tip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s", text);
}
std::string RuleName(const Definition& d) {
    if (d.rule == Rule::Isolation) return "Keep OUT " + to_string(d.pin) + " unchanged";
    if (d.rule == Rule::Bias) return "Preserve the Dense bias";
    return "Zero the loss contribution";
}
std::string Expectation(const Definition& d) {
    if (d.rule == Rule::Isolation)
        return "Mask IN " + to_string(d.edit.pin) + ". Scores on the sibling branch must stay unchanged.";
    if (d.rule == Rule::Bias)
        return "Zero IN " + to_string(d.edit.pin) + ". Every item should retain the same Dense bias.";
    return "Set loss #" + to_string(d.edit.node) +
           " to zero. Its contribution should vanish while every class "
           "probability stays fixed.";
}
std::string Title(const Step& s) { return std::string(s.relu ? "ReLU #" : "Dense #") + to_string(s.node); }

// Show the fork at the edit. The full upstream chain stays available under
// Graph details.
void Diagram(const Definition& d) {
    const auto& path = d.path;
    const auto pos = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x, u = ImGui::GetFontSize();
    const bool mask = d.rule != Rule::ZeroWeight;
    const bool wide = w >= 27 * u;
    const float h = u * 3.7f, gap = u * 1.5f;
    const float height = wide ? (mask ? 2 * h + u : h) : 2 * h + gap;
    auto* draw = ImGui::GetWindowDrawList();
    const auto center = [&](float x, float y) { return ImVec2(pos.x + x, pos.y + y); };
    const auto half = wide ? w * .205f : w * .235f;
    const auto label = [&](ImVec2 p, const std::string& line, ImVec4 col, float dy) {
        const float extent = ImGui::CalcTextSize(line.c_str()).x;
        const float size = std::min(u, u * (2 * half - 5) / std::max(1.f, extent));
        draw->AddText(ImGui::GetFont(), size, {p.x - extent * size / (2 * u), p.y + dy - size * .5f},
                      DebuggerU32(col), line.c_str());
    };
    auto node = [&](ImVec2 p, const std::string& name, const std::string& pin, ImVec4 col) {
        draw->AddRectFilled({p.x - half, p.y - h / 2}, {p.x + half, p.y + h / 2},
                            DebuggerU32(DebuggerInputBg()), 5);
        label(p, name, col, -u * .64f);
        label(p, pin, DebuggerBright(), u * .66f);
    };
    const auto source = wide ? center(w * .21f, height * .5f) : center(w * .5f, h / 2);
    const auto& a = path[mask ? path.size() - 2 : path.size() - 1];
    const int parent = mask ? a.parent : a.node;
    const auto& root = *std::find_if(path.begin(), path.end(), [&](const Step& s) { return s.node == parent; });
    for (int i = 0; i < (mask ? 2 : 1); ++i) {
        const auto& s = i ? path.back() : a;
        const auto p = wide ? center(w * .79f, mask ? (i ? height - h / 2 : h / 2) : height * .5f)
                            : center(w * (mask ? (i ? .75f : .25f) : .5f), height - h / 2);
        const ImVec2 from = wide ? ImVec2{source.x + half, source.y} : ImVec2{source.x, source.y + h / 2};
        const ImVec2 to = wide ? ImVec2{p.x - half, p.y} : ImVec2{p.x, p.y - h / 2};
        const float mx = (from.x + to.x) / 2, my = (from.y + to.y) / 2;
        const auto wire = DebuggerU32(DebuggerSuccess());
        draw->AddBezierCubic(from, wide ? ImVec2{mx, from.y} : ImVec2{from.x, my},
                             wide ? ImVec2{mx, to.y} : ImVec2{to.x, my}, to, wire, 1.8f);
        const bool edit = !mask || s.node == d.edit.node;
        node(p, mask ? Title(s) : "Loss #" + to_string(d.edit.node),
             !mask  ? "Weight 0"
             : edit ? "IN " + to_string(s.input)
                    : "OUT " + to_string(s.output),
             edit ? DebuggerWarning() : DebuggerAccentText());
        draw->AddCircleFilled(to, 3, wire);
    }
    node(source, Title(root), "OUT " + to_string(root.output), mask ? DebuggerBright() : DebuggerAccentText());
    draw->AddCircleFilled(wide ? ImVec2{source.x + half, source.y} : ImVec2{source.x, source.y + h / 2}, 3,
                          DebuggerU32(DebuggerSuccess()));
    ImGui::Dummy({w, height});
    Text("Check OUT " + to_string(d.pin) + "    Call 1    " + to_string(d.items) + " x " + to_string(d.width),
         DebuggerAccentText());
    if (ImGui::TreeNode("Graph details and state")) {
        for (const auto& s : path)
            Text(Title(s) + "    IN " + to_string(s.input) + "    OUT " + to_string(s.output));
        Text(d.Local() ? "Rebind to the original complete recording. Baseline "
                         "inputs, outputs and labels must match."
                       : "Generated pair v1. Two synthetic rows and fixed "
                         "three-feature parameters exercise the same connections.");
        Text("Float32 on " + d.device + ". The baseline always uses absolute error 0.00001.");
        ImGui::TreePop();
    }
}
void Summary(const Definition& d, const Outcome& o) {
    const bool pass = o.status == Status::Passed;
    const char* label = pass                            ? "Passed"
                        : o.status == Status::Failed    ? "Failed"
                        : o.status == Status::Cancelled ? "Cancelled"
                        : o.status == Status::Skipped   ? "Skipped"
                                                        : "Blocked";
    Text(label, pass ? DebuggerSuccess() : o.first ? DebuggerDanger() : DebuggerWarning());
    if (!o.message.empty()) Text(o.message);
    if (!o.compared) return;
    if (o.first) {
        auto i = o.first->index;
        if (d.rule == Rule::ZeroWeight && !i)
            Text("First difference in loss contribution");
        else {
            if (d.rule == Rule::ZeroWeight) --i;
            Text("First difference    Item " + to_string(i / d.width + 1) + "    Column " +
                     to_string(i % d.width),
                 DebuggerBright());
        }
        Text("Expected " + Num(o.first->expected) + "    Observed " + Num(o.first->actual));
        Text("Absolute error " + Num(std::abs(o.first->expected - o.first->actual)), DebuggerDanger());
    }
    Text(to_string(o.compared) + " values checked    Max. error " + Num(o.peak));
    if (ImGui::TreeNode("Checked values")) {
        Text("Offset    Expected    Observed");
        for (const auto& e : o.examples)
            Text(to_string(e.index) + "    " + Num(e.expected) + "    " + Num(e.actual),
                 std::abs(e.expected - e.actual) > d.tolerance ? DebuggerDanger() : DebuggerBright());
        if (o.compared > o.examples.size()) Text("Showing the first 12 values.");
        ImGui::TreePop();
    }
}
} // namespace

void View::Execute(const std::string& run, const std::function<controlled::Recipe()>& get) {
    if (stop || !test) return;
    message.clear();
    report.reset();
    if (test->Local() && !get) {
        message = "Open the source graph and its recording.";
        return;
    }
    auto graph = test->Local() ? get().graph : StudioRecording{};
    auto cancel = stop = std::make_shared<std::atomic_bool>(false);
    auto out = std::make_shared<Report>();
    std::weak_ptr<View> view = shared_from_this();
    AsyncTaskManager::Instance().RunAsync(
        "Studio Debugger: regression test",
        [d = *test, run, graph = std::move(graph), cancel, out](LambdaTask&) {
            *out = Run(d, run, d.Local() ? &graph : nullptr, *cancel);
        },
        nullptr,
        [view, cancel, out](bool ok, const std::string&) {
            auto v = view.lock();
            if (!v || *cancel || v->stop != cancel) return;
            v->stop.reset();
            if (!ok) {
                v->message = "Test blocked. Verify the required recording and device.";
                return;
            }
            v->report = std::move(*out);
            v->result = 0;
        });
}

void View::Inspect() {
    if (!report) return;
    const auto& r = *report;
    if (r.control) {
        Text(r.current.status == Status::Passed ? "Current engine passed" : "Current engine failed",
             r.current.status == Status::Passed ? DebuggerSuccess() : DebuggerDanger());
        const char* labels[] = {"Fault simulation", "Current engine"};
        SubViewSelector("##outcome", labels, 2, &result);
        if (result == 0) Text("The simulation deliberately introduces a wrong result to verify the check.");
    }
    Summary(*test, r.control && result == 0 ? *r.control : r.current);
    if (r.baseline) Text(to_string(r.baseline) + " baseline values verified on " + r.device + ".");
}

void View::Contents() {
    BeginCard("##contents");
    CardHeading("Test contents");
    Text("Included", DebuggerSuccess());
    Text("Graph section, edit, observed output, rule, tolerance and required "
         "device.");
    Text(test->Local() ? "Local recording fingerprint, epoch and loss "
                         "coefficients. The source must remain available."
                       : "Synthetic input and parameter generator. The saved "
                         "recording is not required.");
    Text("Excluded", DebuggerInfo());
    Text("Project and run names, paths, dataset rows, learned weights, saved "
         "tensors, credentials and logs.");
    if (ui::SecondaryButton(expanded ? "Hide definition" : "Preview definition")) {
        expanded = !expanded;
    }
    Tip("Review the exact JSON written to the local test slot.");
    if (expanded) {
        Text(to_string(preview.size()) + " bytes before the final newline");
        ImGui::BeginChild("##preview", {0, 14 * ImGui::GetFontSize()}, ImGuiChildFlags_None,
                          ImGuiWindowFlags_HorizontalScrollbar);
        ImGui::TextUnformatted(preview.c_str());
        ImGui::EndChild();
    }
    ImGui::BeginDisabled(!expanded && !reviewed);
    ImGui::Checkbox("I reviewed this definition", &reviewed);
    ImGui::EndDisabled();
    Text("Saving replaces the last regression test in this profile.");
    if (ui::PrimaryButton("Save test locally", reviewed && !stop && !preview.empty(),
                          "Preview and review the definition first.", ui::ButtonSize::Regular, -1)) {
        message = Save(*test) ? "Saved locally. Use Open saved test after restart."
                              : "Could not write the test. Check the debug run folder.";
    }
    if (!message.empty()) Text(message, DebuggerInfo());
    EndCard();
    BeginCard("##guide");
    CardHeading("How to read this");
    Text("Failed means a difference was found. Blocked means a dependency was "
         "missing. Skipped means the required device was unavailable.");
    if (ImGui::TreeNode("Command line")) {
        Text(test->Local() ? "cyxwiz-engine --studio-regression last --run <original-run-id>"
                           : "cyxwiz-engine --studio-regression last");
        Text("The reviewed file is regression/last.json in the debug run folder.");
        ImGui::TreePop();
    }
    EndCard();
}

bool View::Draw(const std::string& run, const std::function<controlled::Recipe()>& recipe) {
    if (!test) return true;
    if (ui::LinkButton("Back to replay")) return true;
    SameLineIfFits(ImGui::CalcTextSize("Open saved test").x + 34);
    if (ui::SecondaryButton("Open saved test", !stop, "Let the test finish first.")) {
        Open(true);
        return !test;
    }
    Text("Create regression test", DebuggerBright());
    ImGui::BeginChild("##regression", {0, 0});
    const bool wide = ImGui::GetContentRegionAvail().x >= 58 * ImGui::GetFontSize() &&
                      ImGui::BeginTable("##workspace", 2, ImGuiTableFlags_SizingStretchProp);
    if (wide) {
        ImGui::TableSetupColumn("Check", ImGuiTableColumnFlags_WidthStretch, 1.85f);
        ImGui::TableSetupColumn("Review", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableNextColumn();
    }
    BeginCard("##rule");
    if (choice >= 0) {
        ImGui::BeginDisabled(bool(stop));
        if (choices.tests.size() > 1) {
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##check", RuleName(*test).c_str())) {
                for (int i = 0; i < int(choices.tests.size()); ++i) {
                    const auto& t = choices.tests[i];
                    if (ImGui::Selectable(RuleName(t).c_str(), i == choice)) {
                        choice = i;
                        test = mode ? t : Portable(t);
                        Invalidate();
                    }
                }
                ImGui::EndCombo();
            }
        } else
            Text(RuleName(*test), DebuggerBright());
        const char* modes[] = {"Synthetic", "Local recording"};
        const int previous = mode;
        SubViewSelector("##state", modes, 2, &mode);
        if (mode != previous) {
            const double tolerance = test->tolerance;
            const auto& t = choices.tests[choice];
            test = mode ? t : Portable(t);
            test->tolerance = tolerance;
            Invalidate();
        }
        ImGui::EndDisabled();
    } else
        Text("Reopened test    " + RuleName(*test), DebuggerBright());
    Text(test->Local() ? "Original recording    Epoch " + to_string(test->epoch)
                       : "Generated inputs and parameters",
         DebuggerInfo());
    Text(Expectation(*test));
    Diagram(*test);
    EndCard();
    BeginCard("##assertion");
    CardHeading("Check the expectation");
    Text("Absolute tolerance");
    ui::NumberFieldOptions opt;
    opt.min = 0;
    opt.max = 0.01;
    opt.format = "%.9g";
    opt.width = std::min(155.f, ImGui::GetContentRegionAvail().x);
    opt.hint = "Maximum absolute error for one observed value. The baseline "
               "tolerance stays fixed.";
    ImGui::BeginDisabled(bool(stop));
    if (ui::NumberField("##tolerance", &test->tolerance, opt)) Invalidate();
    ImGui::EndDisabled();
    Text("Required device    " + test->device);
    if (stop) {
        Text("Verifying the baseline and checking the result...");
        if (ui::SecondaryButton("Cancel")) {
            *stop = true;
            stop.reset();
            message = "Cancelled. No result retained.";
        }
    } else {
        if (ui::PrimaryButton(test->Local() ? "Run test" : "Run both versions", true, nullptr,
                              ui::ButtonSize::Regular, -1))
            Execute(run, recipe);
        Tip(test->Local() ? "Verify the original run and evaluate the selected edit."
                          : "Run the current calculation and a simulated fault on the same "
                            "generated inputs.");
        if (!test->Local() && !report) Text("Compare a simulated fault with the current engine calculation.");
        Inspect();
    }
    EndCard();
    if (wide) ImGui::TableNextColumn();
    Contents();
    if (wide) ImGui::EndTable();
    ImGui::EndChild();
    return false;
}

} // namespace cyxwiz::regression
