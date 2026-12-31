#include "../../core/execution_device_preferences.h"
#include "../../core/live_graph_compile.h"
#include "../../core/studio_paired_inputs.h"
#include "../../core/graph_model.h"
#include "../icons.h"
#include "../ui_widgets.h"
#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace pi = paired;
namespace {
using std::to_string;
std::string Number(double v, const char *fmt = "%.7g") {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v == 0 ? 0.0 : v);
    return buf;
}
void Line(const std::string &text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Hint(const std::string &text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal) &&
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup)) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22);
        ImGui::TextUnformatted(text.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}
void Pair(const char *key, const std::string &value, ImVec4 color = DebuggerBright()) {
    Line(key);
    RightAlignOnLine(ImGui::CalcTextSize(value.c_str()).x);
    Line(value, color);
}
std::string ShortRun(const std::string &id) {
    return "#" + id.substr(id.size() > 6 ? id.size() - 6 : 0);
}

using Mode = pi::Mode;
using Type = gui::NodeType;
const char *Name(Mode mode) {
    switch (mode) {
    case Mode::Future:
        return "Future token";
    case Mode::Padding:
        return "Padding mask";
    case Mode::Reset:
        return "LSTM reset";
    default:
        return "Row alignment";
    }
}
const char *Question(Mode mode) {
    switch (mode) {
    case Mode::Future:
        return "Can a later token change an earlier output?";
    case Mode::Padding:
        return "Can a padded key affect real queries?";
    case Mode::Reset:
        return "Does the previous window affect this one?";
    default:
        return "Does each prediction follow its input?";
    }
}
std::string Stage(const pi::Call &c) {
    return c.name + " #" + to_string(c.node) + (c.loss ? " · per-item loss" : " OUT " + to_string(c.pin));
}
std::string Coord(const pi::Result &result, pi::Point point) {
    auto &c = result.calls[point.call];
    const auto w = c.Width();
    std::string first = result.settings.mode == Mode::Rows ? "" : to_string(result.settings.sample) + ", ";
    return "[" + first + to_string(point.offset / w) + (c.loss ? "" : ", " + to_string(point.offset % w)) +
           "]";
}
// All dense displays are paged around the selection, even for wide tensors.
void Cell(const std::string &text, float width, ImVec4 color, bool selected = false) {
    const auto a = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetFrameHeight();
    auto *draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(a, {a.x + width, a.y + h}, DebuggerU32(color, .17f), 3);
    if (selected)
        draw->AddRect(a, {a.x + width, a.y + h}, DebuggerU32(DebuggerAccentText()), 3, 0, 2);
    auto size = ImGui::CalcTextSize(text.c_str());
    draw->PushClipRect(a, {a.x + width, a.y + h}, true);
    draw->AddText({a.x + (width - size.x) / 2, a.y + (h - size.y) / 2}, DebuggerU32(color), text.c_str());
    draw->PopClipRect();
}
} // namespace
struct StudioDebuggerPanel::PairedView {
    pi::Settings settings;
    pi::Result result;
    std::shared_ptr<std::atomic_bool> stop;
    std::optional<PendingExecutionDeviceSelection> device;
    uint64_t revision = 0, capture = 0;
    std::string project, run, label;
    int page = 1;
    bool pending = true, columns = false, separate = false;
    ~PairedView() { Cancel(); }
    void Cancel() {
        if (stop)
            *stop = true;
        stop.reset();
        pending = false;
    }
    void Again(int next = 1) {
        Cancel();
        result = {};
        report = {};
        point = {};
        pending = true;
        page = next;
    }

    pi::Tolerance tolerance;
    pi::Report report;
    pi::Point point;
    struct Choice {
        int node;
        Type type;
        std::string name;
    };
    std::vector<Choice> choices;
    void Choose(const StudioRecording &graph) {
        for (const auto &n : graph.nodes) {
            auto type = Type(n.type);
            if (type == Type::LSTM || type == Type::MultiHeadAttention || type == Type::TransformerDecoder ||
                type == Type::CyxTransformerDecoder)
                choices.push_back({n.id, type, n.name + " #" + to_string(n.id)});
        }
        if (!choices.empty()) {
            auto &c = choices.front();
            settings.mode = c.type == Type::LSTM                 ? Mode::Reset
                            : c.type == Type::MultiHeadAttention ? Mode::Padding
                                                                 : Mode::Future;
            settings.node = c.node;
        }
    }
    void Setup(StudioDebuggerPanel &, bool, bool);
    void Outcome();
    void TensorMap();
    void Path();
    void Inputs();
    void Matrix();
    void Inspect(pi::Point p) {
        point = p;
        if (!columns && !separate)
            page = 3;
    }
    bool Ready() const { return result.complete && !stop && !pending && tolerance.Valid(); }
};
void StudioDebuggerPanel::PairedView::Setup(StudioDebuggerPanel &panel, bool ready, bool wide) {
    BeginCard("##target");
    CardHeading(ICON_FA_BULLSEYE "  Test setup");
    Line("Saved run");
    ImGui::SetNextItemWidth(-1);
    std::string change;
    if (ImGui::BeginCombo("##pairedRun", ShortRun(run).c_str())) {
        for (const auto &row : panel.training_run_rows_)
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
        panel.replay_.check_pair = true;
        return;
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##pairedEpoch", ("Epoch " + to_string(panel.replay_.epoch)).c_str())) {
        for (auto &c : panel.shown_training_captures_)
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

    Line("Check");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##mode", Name(settings.mode))) {
        for (auto m : {Mode::Rows, Mode::Future, Mode::Padding, Mode::Reset}) {
            if (ImGui::Selectable(Name(m), settings.mode == m) && settings.mode != m) {
                Cancel();
                settings = {};
                settings.mode = m;
                result = {};
                point = {};
                report = {};
            }
        }
        ImGui::EndCombo();
    }
    Hint(Question(settings.mode));
    const auto mode = settings.mode;
    if (!wide)
        Line(Question(mode), DebuggerBright());
    if (mode != Mode::Rows) {
        auto supports = [&](const Choice &c) {
            if (mode == Mode::Reset)
                return c.type == Type::LSTM;
            if (mode == Mode::Padding)
                return c.type == Type::MultiHeadAttention;
            return c.type != Type::LSTM;
        };
        const Choice *current = nullptr;
        for (const auto &c : choices)
            if (supports(c) && (!current || settings.node == c.node))
                current = &c;
        if (!current) {
            Line("This graph has no compatible sequence call.", DebuggerWarning());
            ready = false;
        } else {
            settings.node = current->node;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##node", current->name.c_str())) {
                for (const auto &c : choices)
                    if (supports(c) && ImGui::Selectable(c.name.c_str(), c.node == settings.node) &&
                        c.node != settings.node) {
                        Cancel();
                        settings.node = c.node;
                        settings.sample = settings.position = 0;
                        result = {};
                    }
                ImGui::EndCombo();
            }
            Hint(current->name);
        }
    }
    auto field = [&](const char *label, size_t &value, int min, int max, const char *hint) {
        Line(label);
        int n = int(value);
        if (ui::NumberField(label, &n, min, max, 1, ImGui::GetContentRegionAvail().x * .45f, hint)) {
            Cancel();
            result = {};
            value = size_t(n);
        }
    };
    if (mode == Mode::Rows) {
        if (!settings.position)
            settings.position = 1;
        field("Rotate left by", settings.position, 1, 4095,
              "B starts with this A row. Compare each item at its new position.");
        if (ImGui::Checkbox("Leave labels in place", &settings.freeze_labels)) {
            Cancel();
            result = {};
        }
        Hint("Negative control. Keep the original target order while moving inputs on the private copy.");
        if (settings.freeze_labels) {
            Line("Negative control · labels stay in A order.", DebuggerWarning());
            if (ui::LinkButton("Use aligned labels")) {
                settings.freeze_labels = false;
                Again();
            }
        }
    } else {
        field("Batch row", settings.sample, 0, 4095, "Zero-based item in the fixed evaluation batch.");
        if (mode != Mode::Reset) {
            field("Key position", settings.position, 0, 4095,
                  "Zero automatically selects a suitable key. Add 2 to feature 0.");
            Line(mode == Mode::Future ? "0 selects the last real key. Check earlier queries."
                                      : "0 selects the first padded key. Check real queries.");
        } else {
            Line("Intervening window");
            const char* windows[] = {"Reversed window", "Opposite signs", "Shifted window"};
            int prior = int(settings.prior);
            SubViewSelector("##prior", windows, 3, &prior);
            if (prior != int(settings.prior)) {
                Cancel();
                result = {};
                settings.prior = pi::Prior(prior);
            }
            Hint("Reverse real steps, negate each feature or add 0.75. Then evaluate the original window again.");
        }
    }
    if (stop) {
        if (ui::SecondaryButton("Cancel"))
            Cancel();
    } else if (ui::PrimaryButton("Compare inputs", ready, "Choose an epoch and a compatible check."))
        Again();
    Hint("Reproduce the original output before testing a change on a private copy.");
    EndCard();
    BeginCard("##tol");
    CardHeading(ICON_FA_SCALE_BALANCED "  Tolerance");
    ui::NumberFieldOptions opt;
    opt.min = 0;
    opt.max = 1;
    opt.format = "%.9g";
    opt.width = ImGui::GetContentRegionAvail().x;
    Line("Absolute");
    opt.hint = "Fixed allowance near zero. The baseline still requires a match within 0.00001.";
    bool edit = ui::NumberField("##abs", &tolerance.absolute, opt);
    Line("Relative");
    opt.hint = "Additional allowance for each unit of the original magnitude.";
    edit |= ui::NumberField("##rel", &tolerance.relative, opt);
    Line("Allowed = absolute + relative × |A|");
    if (ui::LinkButton("Reset tolerances")) {
        tolerance = {};
        edit = true;
    }
    if (edit)
        report = result.Compare(tolerance);
    if (!tolerance.Valid())
        Line("Enter two finite values from 0 to 1.", DebuggerWarning());
    if (!wide && result.complete && ui::LinkButton("View comparison"))
        page = 1;
    EndCard();
    if (result.complete || result.compared) {
        BeginCard("##evidence");
        CardHeading("Evidence");
        Pair("Compute", result.device);
        Pair("Baseline values", to_string(result.compared));
        Pair("Largest error", Number(result.peak));
        Line("Fixed baseline limit 0.00001");
        Pair("Elapsed", Number(result.elapsed_ms, "%.2f") + " ms");
        Pair("Snapshot", Number(result.snapshot_bytes / 1024., "%.1f") + " KiB");
        Pair("Retained values", Number(result.ValueBytes() / 1024., "%.1f") + " KiB");
        Pair("Device reads", Number(result.read_bytes / 1024., "%.1f") + " KiB");
        EndCard();
    }
}
void StudioDebuggerPanel::PairedView::Inputs() {
    const auto &r = result;
    const bool rows = settings.mode == Mode::Rows;
    const bool reset = settings.mode == Mode::Reset;
    BeginCard("##inputs");
    CardHeading(ICON_FA_CODE_BRANCH "  Input pair");
    if (rows)
        Line(settings.freeze_labels ? "Negative control · only inputs move"
                                    : "Inputs and targets rotate together",
             settings.freeze_labels ? DebuggerWarning() : DebuggerInfo());
    else if (reset)
        Line(settings.prior == pi::Prior::Reversed ? "B follows a reversed window. A and B receive the same input."
             : settings.prior == pi::Prior::Opposite ? "B follows a sign reversal. A and B receive the same input."
             : "B follows a shift of +0.75. A and B receive the same input.");
    else
        Line("Row " + to_string(settings.sample) + " · feature 0 at key " + to_string(settings.position) +
                 " changes from " + Number(r.original) + " to " + Number(r.changed),
             DebuggerInfo());
    const float u = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x;
    const float min_width = rows ? ImGui::CalcTextSize(("r" + to_string(r.rows - 1)).c_str()).x + .85f * u
                                 : 4.5f * u;
    const size_t shown = std::min(r.rows, size_t(std::max(1, int((w - 2 * u) / min_width))));
    const float left = ImGui::GetCursorPosX() + 2 * u;
    const auto &call = r.calls[point.call];
    const size_t focus = rows || reset ? point.offset / call.Width() : settings.position;
    const size_t start = std::min(r.rows - shown, focus > shown / 2 ? focus - shown / 2 : 0u);
    const float cw = (w - 2 * u) / shown;
    for (int j = 0; j < 3; ++j) {
        Line(j == 0 ? " " : j == 1 ? "A" : "B");
        for (size_t slot = 0; slot < shown; ++slot) {
            size_t i = start + slot;
            // On large batches keep both selected positions visible even
            // when the permutation wraps around opposite ends of the batch.
            if (rows && shown > 1 && shown < r.rows) {
                const size_t paired_row = r.BRow(focus);
                if (paired_row < start || paired_row >= start + shown) {
                    const auto nearby = std::min(r.rows - shown + 1, focus > (shown-1)/2 ? focus - (shown-1)/2 : 0u);
                    if (paired_row < start)
                        i = slot == 0 ? paired_row : nearby + slot - 1;
                    else
                        i = slot == shown - 1 ? paired_row : nearby + slot;
                }
            }
            ImGui::SameLine(left + slot * cw);
            const auto index = rows && j == 2 ? (i + settings.position) % r.rows : i;
            const float value = rows                                         ? 0
                                : j == 2 && !reset && i == settings.position ? r.changed
                                                                             : r.features[i];
            const std::string text = !j     ? to_string(i)
                                     : rows ? "r" + to_string(index)
                                            : Number(value, "%.3g");
            auto col = !j                                                       ? DebuggerMuted()
                       : j == 2 && (rows || (!reset && i == settings.position)) ? DebuggerAccentText()
                                                                                : DebuggerBright();
            Cell(text, cw - 2, col, rows && j && index == focus);
            ImGui::Dummy({cw - 2, ImGui::GetFrameHeight()});
            if (j)
                Hint(rows ? "Input row " + to_string(index) + " · class " +
                                to_string(r.labels[settings.freeze_labels ? i : index])
                          : "Feature 0 at " + to_string(i) + " = " + Number(value, "%.9g"));
        }
    }
    if (rows)
        Line("Compare A row " + to_string(focus) + " with B row " + to_string(r.BRow(focus)) + ".");
    else if (!reset) {
        Line(to_string(r.length) + (r.length == 1 ? " real step. " : " real steps. ") +
             (call.checked_rows == 1 ? "Check query 0." : "Check queries 0 to " + to_string(call.checked_rows - 1) + "."));
        if (ImGui::TreeNode("Inspect attention mask")) {
            Line(r.causal ? "Causal · keys up to the query" : "Bidirectional · all real keys");
            if (r.window)
                Line("Window " + to_string(r.window));
            const size_t count =
                std::min(r.rows, size_t(std::max(1, std::min(12, int((w - 4 * u) / (1.7f * u))))));
            const size_t begin = std::min(start, r.rows - count);
            Line("Query / key     " + to_string(begin) + " – " + to_string(begin + count - 1));
            for (size_t q = begin; q < begin + count; ++q) {
                Line(to_string(q));
                for (size_t k = begin; k < begin + count; ++k) {
                    ImGui::SameLine(0, 2);
                    bool allow = k < r.length && (!r.causal || k <= q) && (!r.window || k + r.window > q);
                    Cell(allow ? ICON_FA_CHECK : "-", 1.55f * u, allow ? DebuggerSuccess() : DebuggerMuted(),
                         k == settings.position);
                    ImGui::Dummy({1.55f * u, ImGui::GetFrameHeight()});
                    Hint("Declared mask · query " + to_string(q) + " / key " + to_string(k) +
                         (allow ? " · allowed" : " · blocked"));
                }
            }
            Line("Declared access. The outline marks the edited key.");
            ImGui::TreePop();
        }
    }
    EndCard();
}

void StudioDebuggerPanel::PairedView::Matrix() {
    const auto &r = result;
    BeginCard("##compare");
    CardHeading(ICON_FA_TABLE_CELLS "  Output comparison");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##call", Stage(r.calls[point.call]).c_str())) {
        for (size_t j = 0; j < r.calls.size(); ++j) {
            auto name = Stage(r.calls[j]);
            if (ImGui::Selectable(name.c_str(), point.call == j) && point.call != j)
                point = {j, 0};
        }
        ImGui::EndCombo();
    }
    Hint(Stage(r.calls[point.call]));
    const auto &c = r.calls[point.call];
    const auto width = c.Width();
    const auto count = report.path[point.call];
    Line(to_string(count.different) + " outside · " + to_string(count.checked) + " checked · " +
         to_string(c.a.size() - count.checked) + " excluded");
    const float u = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x;
    const size_t nx = std::min(width, size_t(std::max(1, std::min(16, int((w - 3.5f * u) / ((width <= 100 ? 1.8f : 2.8f) * u))))));
    const size_t ny = std::min(c.rows, size_t(10));
    const size_t sx = (point.offset % width) / nx * nx, sy = (point.offset / width) / ny * ny;
    const float cw = std::min(5 * u, std::max(u, (w - 3.4f * u) / nx));
    Line(c.loss ? "Row × loss" : settings.mode == Mode::Rows ? "Row × channel" :
         settings.mode == Mode::Reset ? "Step × channel" : "Query × channel");
    for (int y = -1; y < int(ny) && (y < 0 || sy + y < c.rows); ++y) {
        auto pos = ImGui::GetCursorPosX();
        Line(y < 0 ? " " : to_string(sy + y));
        for (size_t x = sx; x < std::min(width, sx + nx); ++x) {
            ImGui::SameLine(pos + 3.3f * u + (x - sx) * cw);
            if (y < 0) {
                Cell(to_string(x), cw - 2, DebuggerMuted());
                ImGui::Dummy({cw - 2, ImGui::GetFrameHeight()});
                continue;
            }
            const size_t i = (sy + y) * width + x;
            const bool skip = sy + y >= c.checked_rows;
            const double d = r.Difference(c, i);
            const bool fail = !std::isfinite(d) || d > tolerance.Limit(c.a[i]);
            Cell(skip   ? "-"
                 : fail ? ICON_FA_XMARK
                        : ICON_FA_CHECK,
                 cw - 2,
                 skip   ? DebuggerMuted()
                 : fail ? DebuggerDanger()
                        : DebuggerSuccess(),
                 point.offset == i);
            ImGui::PushID(int(i));
            if (ImGui::InvisibleButton("##element", {cw - 2, ImGui::GetFrameHeight()}))
                Inspect({point.call, i});
            Hint(Coord(r, {point.call, i}) +
                 (skip   ? " · excluded"
                  : fail ? " · outside"
                         : " · within") +
                 "\nDifference " + Number(d) + "   Allowed " + Number(tolerance.Limit(c.a[i])));
            ImGui::PopID();
        }
    }
    Line(ICON_FA_CHECK "  Within    " ICON_FA_XMARK "  Outside     -  Excluded");
    if (nx < width || ny < c.rows)
        Line("Showing part of this tensor. Use Element to jump to any value.");
    if (!columns && !separate && ui::LinkButton("Inspect element"))
        page = 3;
    EndCard();
}
void StudioDebuggerPanel::PairedView::Outcome() {
    BeginCard("##verdict");
    if (!Ready()) {
        if (stop || pending)
            Line("Verifying the original and comparing inputs...", DebuggerInfo());
        else {
            Line("No comparison", DebuggerWarning());
            Line(result.error.empty() ? "Review setup and compare the inputs." : result.error,
                 DebuggerBright());
            if (!columns && ui::SecondaryButton("Review setup"))
                page = 0;
        }
        EndCard();
        return;
    }
    Line(Question(settings.mode), DebuggerBright());
    if (report.first) {
        auto first = *report.first;
        Line("First difference · " + Stage(result.calls[first.call]), DebuggerDanger());
        Line(Coord(result, first) + "   " + to_string(report.different) + " of " + to_string(report.checked) +
             " outside tolerance");
        if (ui::SecondaryButton("Inspect first"))
            Inspect(first);
        Hint("First checked value outside tolerance in execution, row and channel order.");
    } else {
        Line(ICON_FA_CIRCLE_CHECK "  All " + to_string(report.checked) + " checked values agree",
             DebuggerSuccess());
        Line("Largest difference " + Number(report.peak));
    }
    EndCard();
    Inputs();
    Matrix();
}
void StudioDebuggerPanel::PairedView::Path() {
    BeginCard("##path");
    CardHeading(ICON_FA_CODE_BRANCH "  Execution order");
    if (!Ready())
        Line("Compare inputs to see the verified path.");
    else {
        bool loss = false;
        for (size_t i = 0; i < result.calls.size(); ++i) {
            const auto &c = result.calls[i];
            if (c.loss && !loss) {
                Line("Derived cross-entropy per item", DebuggerInfo());
                loss = true;
            }
            const auto count = report.path[i];
            ImGui::PushID(int(i));
            const auto title = (c.loss ? std::string() : to_string(i + 1) + "   ") + Stage(c);
            if (ImGui::Selectable(title.c_str(), point.call == i)) {
                point = {i, 0};
                if (!columns)
                    page = 1;
            }
            Hint(title + " · show this output in comparison");
            Line(std::string(report.first && report.first->call == i ? "First · " : "") +
                     to_string(count.checked) + " checked · " + to_string(count.different) + " outside",
                 count.different ? DebuggerDanger() : DebuggerMuted());
            ImGui::PopID();
        }
    }
    EndCard();
}
void StudioDebuggerPanel::PairedView::TensorMap() {
    BeginCard("##inspector");
    CardHeading(ICON_FA_BULLSEYE "  Tensor inspector");
    if (!Ready()) {
        Line("Select a result to inspect its values.");
        EndCard();
        return;
    }
    const auto &r = result;
    const auto &c = r.calls[point.call];
    Line(Stage(c), DebuggerBright());
    int offset = int(point.offset);
    Line("Element · zero-based");
    if (ui::NumberField("##element", &offset, 0, int(c.a.size() - 1), 1,
                        ImGui::GetContentRegionAvail().x * .45f, "Jump to a flat output offset."))
        point.offset = size_t(offset);
    const size_t i = point.offset, w = c.Width(), row = i / w, b = r.BRow(row);
    Line(Coord(r, point), DebuggerAccentText());
    if (settings.mode == Mode::Rows) {
        Pair("A row", to_string(row) + " · class " + to_string(r.labels[row]));
        Pair("B row", to_string(b) + " · class " + to_string(r.labels[settings.freeze_labels ? b : row]));
    } else
        Line(c.rows == 1 ? "Item · final output · channel" : settings.mode == Mode::Reset ? "Item · step · channel" : "Item · query · channel");
    const double d = r.Difference(c, i), limit = tolerance.Limit(c.a[i]);
    const bool skip = row >= c.checked_rows, outside = !std::isfinite(d) || d > limit;
    Pair("A · original", Number(c.a[i], "%.9g"));
    Pair("B · paired", Number(c.b[b * w + i % w], "%.9g"));
    ImGui::Separator();
    Pair("Difference", Number(d, "%.10g"));
    Pair("Allowed", Number(limit, "%.10g"));
    Line(skip      ? "Excluded from this check"
         : outside ? "Outside tolerance"
                   : "Within tolerance",
         skip      ? DebuggerMuted()
         : outside ? DebuggerDanger()
                   : DebuggerSuccess());
    if (report.first && report.first->call == point.call && report.first->offset == i)
        Line("First observed difference in execution order.");
    if (!columns && ui::LinkButton("Show in comparison"))
        page = 1;
    EndCard();
    BeginCard("##coverage");
    CardHeading("Check coverage");
    Pair("Outputs", to_string(r.calls.size()));
    Pair("Values checked", to_string(report.checked));
    Pair("Outside tolerance", to_string(report.different));
    size_t total = 0;
    for (const auto &call : r.calls)
        total += call.a.size();
    Pair("Excluded", to_string(total - report.checked));
    if (settings.mode != Mode::Rows)
        Line("One recorded module boundary and one batch item. Internal stages are not recorded separately.");
    EndCard();
}
void StudioDebuggerPanel::RenderPairedInputs(bool inspector) {
    auto &state = replay_.paired;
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
        state = std::make_shared<PairedView>();
        state->capture = layer_capture_id_;
        state->revision = revision;
        state->project = project;
        state->run = shown_training_run_;
        state->label = layer_capture_label_;
        state->device = device;
        if (const auto &record = ShownTrainingRecord())
            state->Choose(StudioRecording::Decode(record->studio_graph));
    }
    auto view = state;
    auto &v = *view;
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
        auto output = std::make_shared<pi::Result>();
        std::weak_ptr<PairedView> weak = state;
        AsyncTaskManager::Instance().RunAsync(
            "Studio Debugger: paired inputs",
            [stop, req, settings, output](LambdaTask &) { *output = pi::Read(*req, settings, *stop); },
            nullptr,
            [weak, stop, output](bool ok, const std::string &) {
                auto target = weak.lock();
                if (!target || *stop || target->stop != stop)
                    return;
                target->stop.reset();
                target->result =
                    ok ? std::move(*output) : pi::Result{"Could not finish the saved evaluation."};
                if (target->result.complete) {
                    target->settings = target->result.settings;
                    target->report = target->result.Compare(target->tolerance);
                    target->point = target->report.first.value_or(pi::Point{});
                } else
                    target->page = 1;
            });
    }
    const float u = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const bool embedded = !inspector_beside_workspace_ && width >= 73 * u;
    const bool wide = embedded || (inspector_beside_workspace_ && width >= 52 * u);
    v.columns = wide;
    v.separate = inspector_beside_workspace_;
    if (!ready)
        v.page = 0;
    if (!wide) {
        const char *pages[] = {"Setup", "Result", "Path", "Tensor"};
        if (inspector_beside_workspace_ && v.page == 3)
            v.page = 1;
        SubViewSelector("##pairedTabs", pages, inspector_beside_workspace_ ? 3 : 4, &v.page);
    }
    ImGui::BeginChild("##pairedBody", ImVec2(0, 0));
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
