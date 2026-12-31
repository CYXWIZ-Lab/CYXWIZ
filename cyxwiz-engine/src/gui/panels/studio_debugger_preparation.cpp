#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "../../core/debug_preparation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace {
using namespace debug_prep;

void Help(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", text);
}

std::string Number(double v) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.8g", v);
    return text;
}

void Detail(const char* name, const std::string& value, ImVec4 tone = DebuggerText()) {
    const float w = ImGui::GetContentRegionAvail().x;
    const float x = ImGui::GetCursorPosX();
    const float width = ImGui::CalcTextSize(value.c_str()).x;
    ImGui::PushTextWrapPos(0.f);
    ImGui::TextColored(DebuggerMuted(), "%s", name);
    if (width + ImGui::CalcTextSize(name).x + 20 < w) {
        // SameLine(offset) would count the row history group's indent twice.
        ImGui::SameLine();
        ImGui::SetCursorPosX(x + w - width - 2.f);
    }
    ImGui::TextColored(tone, "%s", value.c_str());
    ImGui::PopTextWrapPos();
}

ImVec4 PartColor(int part) { return part == 0 ? DebuggerSuccess() : part == 1 ? DebuggerInfo() : DebuggerWarning(); }

void Split(const History& h, const Row* row) {
    if (row) Detail("Partition", Part(row->part), PartColor(row->part));
    const size_t counts[] = {h.train, h.validation, h.test};
    const auto sum = double(h.train) + double(h.validation) + double(h.test);
    if (!sum) return;
    const float w = ImGui::GetContentRegionAvail().x;
    const auto p = ImGui::GetCursorScreenPos();
    float start = p.x;
    for (int i = 0; i < 3; ++i) {
        const float end = start + w * float(counts[i] / sum);
        if (end - start > 2)
            ImGui::GetWindowDrawList()->AddRectFilled({start, p.y}, {end - 2, p.y + 7}, DebuggerU32(PartColor(i)), 2);
        start = end;
    }
    ImGui::Dummy({w, 8});
    for (int i = 0; i < 3; ++i)
        Detail(Part(i), std::to_string(counts[i]), PartColor(i));
    ImGui::TextWrapped("Membership before class balancing. Repeated draws do not change the partition.");
}

struct Step {
    const char* label;
    const char* help;
    int node;
};

std::string Output(const Row& row, const Column& c, size_t j) {
    if (!c.normalized) return "Unavailable";
    return Number((float(row.values[j]) - float(c.mean)) / float(c.deviation));
}

void Histogram(const Column& c, double value, bool filled, bool whole) {
    if (c.bins.empty()) return;
    ImGui::Spacing();
    ImGui::TextWrapped(ICON_FA_CHART_COLUMN "  %s · %zu values", whole ? "Train distribution" : "Recorded Train values",
                       c.contributors);
    const int peak = *std::max_element(c.bins.begin(), c.bins.end());
    if (peak <= 0) return;
    const auto p = ImGui::GetCursorScreenPos();
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const float height = ImGui::GetTextLineHeight() * 5.f;
    const float bar = width / float(c.bins.size());
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(p, {p.x + width, p.y + height}, DebuggerU32(DebuggerPanelBg()), 5.f);
    for (size_t i = 0; i < c.bins.size(); ++i) {
        const float x = p.x + float(i) * bar;
        const float top = p.y + height * (1.f - float(c.bins[i]) / float(peak));
        if (c.bins[i])
            draw->AddRectFilled({x, top}, {x + std::max(1.f, bar - 1.f), p.y + height}, DebuggerU32(DebuggerAccent()),
                                1.f);
    }
    const double unit = c.high > c.low ? (value - c.low) / (c.high - c.low) : 0.5;
    const float x = p.x + width * float(std::clamp(unit, 0., 1.));
    draw->AddLine({x, p.y}, {x, p.y + height}, DebuggerU32(DebuggerSuccess()), 2.f);
    draw->AddCircleFilled({x, p.y + 3}, 3.f, DebuggerU32(DebuggerSuccess()));
    ImGui::Dummy({width, height});
    if (ImGui::IsItemHovered()) {
        const int bin = std::clamp(int((ImGui::GetIO().MousePos.x - p.x) / bar), 0, int(c.bins.size()) - 1);
        const double delta = (c.high - c.low) / double(c.bins.size());
        ImGui::SetTooltip("%.6g to %.6g\n%d Train values", c.low + bin * delta, c.low + (bin + 1) * delta, c.bins[bin]);
    }
    Detail(filled ? "Fill value" : "Row value", Number(value), DebuggerSuccess());
    if (value < c.low || value > c.high) ImGui::TextWrapped("Outside the observed Train range.");
}

void Columns(const History& h, const Row& row, int step, int& selected) {
    const bool normalize = step == 4;
    const bool wide = ImGui::GetContentRegionAvail().x >= 340.f;
    const bool table = wide && ImGui::BeginTable("##prepFeatures", 3,
                                                 ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp |
                                                     ImGuiTableFlags_Resizable);
    if (table) {
        ImGui::TableSetupColumn("Column", ImGuiTableColumnFlags_WidthStretch, 1.f);
        ImGui::TableSetupColumn("Before", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("After", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableHeadersRow();
    }
    for (size_t j = 0; j < h.columns.size(); ++j) {
        const auto& c = h.columns[j];
        const auto before = !normalize && row.missing[j] ? std::string("Missing") : Number(row.values[j]);
        const auto after = normalize ? Output(row, c, j) : Number(row.values[j]);
        if (table) ImGui::TableNextColumn();
        ImGui::PushID(int(j));
        const float w = std::max(1.f, ImGui::GetContentRegionAvail().x);
        const auto pos = ImGui::GetCursorScreenPos();
        const auto size = ImGui::CalcTextSize(c.name.c_str(), nullptr, false, w - 6.f);
        if (ImGui::Selectable("##feature", int(j) == selected, table ? ImGuiSelectableFlags_SpanAllColumns : 0,
                              {0, size.y + 6.f}))
            selected = int(j);
        ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), ImGui::GetFontSize(), {pos.x + 3, pos.y + 3},
                                            DebuggerU32(int(j) == selected ? DebuggerAccentText() : DebuggerText()),
                                            c.name.c_str(), nullptr, w - 6.f);
        Help("Select a feature to inspect its fitted values and distribution.");
        if (table) {
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", before.c_str());
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos();
            ImGui::TextColored(after == before ? DebuggerText() : DebuggerSuccess(), "%s", after.c_str());
            ImGui::PopTextWrapPos();
        } else {
            Detail("Before", before);
            Detail("After", after, after == before ? DebuggerText() : DebuggerSuccess());
        }
        ImGui::PopID();
    }
    if (table) ImGui::EndTable();
    if (h.width > h.columns.size()) ImGui::TextWrapped("Recorded %zu of %zu features.", h.columns.size(), h.width);
    if (normalize) ImGui::TextWrapped("Calculated from saved parameters. Live tensor rounding may differ.");
    Histogram(h.columns[selected], row.values[selected], row.missing[selected], h.whole);
}

void Browse(const History& h, size_t& row, int& filter) {
    const char* filters[] = {"All rows", "Train", "Validation", "Test", "Missing values"};
    ImGui::TextUnformatted("Source row");
    Help("Zero-based row number in the recorded source. Editing this does not change the graph or rerun training.");
    SameLineIfFits(100.f);
    ImGui::SetNextItemWidth(std::min(96.f, ImGui::GetContentRegionAvail().x));
    uint64_t input = row;
    if (ImGui::InputScalar("##recordedRow", ImGuiDataType_U64, &input, nullptr, nullptr, nullptr,
                           ImGuiInputTextFlags_EnterReturnsTrue)) {
        row = size_t(std::clamp<uint64_t>(input, h.first, h.first + h.rows.size() - 1));
        filter = -1;
    }
    SameLineIfFits(155.f);
    ImGui::SetNextItemWidth(std::min(152.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##prepFilter", filters[filter + 1])) {
        for (int i = -1; i <= 3; ++i) {
            const auto subset = h.Filter(i);
            ImGui::BeginDisabled(subset.empty());
            if (ImGui::Selectable(filters[i + 1], filter == i)) {
                filter = i;
                if (std::find(subset.begin(), subset.end(), row) == subset.end()) row = subset.front();
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    const auto ids = h.Filter(filter);
    const auto here = std::find(ids.begin(), ids.end(), row);
    if (here == ids.end()) {
        filter = -1;
        return;
    }
    const auto index = size_t(here - ids.begin());
    SameLineIfFits(90.f);
    if (ui::SecondaryButton(ICON_FA_ARROW_LEFT "##earlier", index > 0, "Previous recorded row in this selection"))
        row = ids[index - 1];
    SameLineIfFits(42.f);
    if (ui::SecondaryButton(ICON_FA_ARROW_RIGHT "##later", index + 1 < ids.size(),
                            "Next recorded row in this selection"))
        row = ids[index + 1];
    SameLineIfFits(132.f);
    ImGui::TextWrapped("%zu of %zu", index + 1, ids.size());
    if (!h.whole)
        ImGui::TextWrapped("Recorded rows %zu to %zu of %zu. Run Local Debug at another row to move the window.",
                           h.first, h.first + h.rows.size() - 1, h.total);
    ImGui::Spacing();
}
} // namespace

void StudioDebuggerPanel::RenderPreparation(bool inspector) {
    using namespace debug_prep;
    const auto& trace = session_.training_trace;
    const bool saved = !shown_training_run_.empty();
    const bool live = !saved && !parked_latest_ && !session_.training_trace_historical && trace.available &&
                      trace.status == "running";
    const bool runtime = !saved && session_.mode == StudioDebuggerRunMode::RuntimeTrace && trace.available;
    const bool training = saved || live || runtime;
    const std::string& run = saved ? shown_training_run_ : training ? trace.run_id : session_.run_id;
    const bool own_trace = training && !run.empty() && trace.run_id == run;
    std::shared_ptr<const History> history = saved ? training_preparation_ : session_.preparation;
    if (live || runtime) {
        history.reset();
        if (live_) history = live_->PreparationFor(run);
    }
    const bool ready = history && !history->origin.empty();
    const auto key = run + (ready ? "/ready" : "/pending");
    if (preparation_run_ != key) {
        preparation_run_ = key;
        preparation_filter_ = -1;
        preparation_row_ = ready ? history->selected : 0;
        preparation_step_ = !ready                    ? 0
                            : history->fill >= 0      ? 2
                            : history->normalize >= 0 ? 4
                            : history->split >= 0     ? 1
                                                      : 0;
        preparation_column_ = 0;
        if (ready) {
            if (const auto* r = history->At(preparation_row_)) {
                const auto changed = std::find(r->missing.begin(), r->missing.end(), true);
                if (changed != r->missing.end()) preparation_column_ = int(changed - r->missing.begin());
            }
        }
    }
    const auto details = [&]() {
        if (ready) {
            Detail("Input", history->origin, DebuggerInfo());
            if (history->origin == "Cache hit")
                ImGui::TextWrapped("Reused prepared data. Earlier build timings do not belong to this step.");
            if (!history->stages.empty()) {
                ImGui::TextWrapped("Recorded steps in completion order");
                for (const auto& event : history->stages) {
                    ImGui::Separator();
                    ImGui::TextWrapped("%s", event.name.c_str());
                    if (event.node >= 0) Detail("Node", "#" + std::to_string(event.node));
                    Detail("Status", event.status);
                    if (event.rows >= 0) Detail("Output rows", std::to_string(event.rows));
                    if (event.seconds >= 0) Detail("Elapsed", Number(event.seconds * 1000) + " ms");
                }
            } else if (history->origin == "Direct input")
                ImGui::TextWrapped("No table preparation was requested.");
            else
                ImGui::TextWrapped("No per-stage measurements were saved.");
        }
        if (own_trace) RenderMaterializationTrace(trace);
    };
    if (!inspector) {
        ImGui::TextColored(DebuggerBright(), ICON_FA_DATABASE "  Data preparation");
        if (own_trace) {
            SameLineIfFits(106.f);
            if (ui::LinkButton("Data Loader")) section_view_[int(StudioDebuggerSection::Runtime)] = 8;
            Help("Open this training run’s Data Loader requests and prefetch activity.");
        }
        SameLineIfFits(97.f);
        if (ui::LinkButton("Saved runs")) {
            SelectSection(StudioDebuggerSection::Overview);
            section_view_[0] = 1;
        }
        Help("Choose a different recording without running the graph again.");
        if (saved && shown_training_record_ && !shown_training_record_->epochs.empty()) {
            SameLineIfFits(110.f);
            if (ui::LinkButton("Sample Trace")) {
                SelectSection(StudioDebuggerSection::Replay);
                replay_.samples = true;
                replay_.scope = 0;
            }
            Help("Inspect retained samples and split evidence from this training run.");
            SameLineIfFits(92.f);
            if (ui::LinkButton("Split audit")) {
                SelectSection(StudioDebuggerSection::Replay);
                replay_.samples = true;
                replay_.scope = 0;
                replay_.trace_tab = 3;
            }
            Help("Return to the split checks for this recording.");
        }
        ImGui::PushTextWrapPos();
        ImGui::TextColored(DebuggerMuted(), "%s", run.empty() ? "No recording selected" : run.c_str());
        ImGui::PopTextWrapPos();
    }
    if (!ready) {
        if (saved && !shown_training_read_)
            ImGui::TextWrapped("Reading preparation history...");
        else if (live)
            ImGui::TextWrapped("Waiting for captured input statistics. Row history requires recording.");
        else
            ImGui::TextWrapped("This recording has no preparation history. Run Local Debug on a loaded table or enable "
                               "training history for a new recording.");
        if (own_trace && !inspector) details();
        return;
    }
    const auto& h = *history;
    if (h.rows.empty()) {
        if (!h.reason.empty())
            ImGui::TextWrapped("%s", h.reason.c_str());
        else
            ImGui::TextWrapped("This run has no selected-row values.");
        if (h.train || h.validation || h.test) Split(h, nullptr);
        if (!inspector) details();
        return;
    }

    const Step stages[] = {
        {ICON_FA_TABLE "  Rows", "Source values before preparation", h.source},
        {ICON_FA_CODE_BRANCH "  Data Split", "Inspect actual membership and counts before sampling", h.split},
        {ICON_FA_WAND_MAGIC_SPARKLES "  Fill missing", "See which missing values changed", h.fill},
        {ICON_FA_LAYER_GROUP "  Data Loader", "Inspect batch assembly without assuming a draw position", h.loader},
        {ICON_FA_SLIDERS "  Normalize", "Inspect per-feature inputs and fitted coefficients", h.normalize}};
    const auto inspect = [&]() {
        const auto* row = h.At(preparation_row_);
        if (!row) return;
        const int j = preparation_column_;
        const auto& c = h.columns[j];
        const auto& selected = stages[preparation_step_];
        ImGui::TextWrapped("%s #%d", selected.label, selected.node);
        Detail("Source row", std::to_string(preparation_row_));
        Detail("Prepared row", std::to_string(preparation_row_));
        Detail("Partition", Part(row->part), PartColor(row->part));
        ImGui::Separator();
        if (preparation_step_ == 2 || preparation_step_ == 4) {
            ImGui::TextWrapped("%s", c.name.c_str());
            if (preparation_step_ == 2) {
                Detail("Strategy", h.strategy);
                Detail("Applied here", row->missing[j] ? "Yes" : "No");
                if (row->missing[j])
                    Detail("Fill value", Number(row->values[j]), DebuggerSuccess());
                else if (c.observed_fill)
                    Detail("Observed fill", Number(c.fill));
                Detail(h.whole ? "Nonempty Train rows" : "Nonempty Train rows in window",
                       std::to_string(c.contributors));
                Detail(h.whole ? "Empty Train rows" : "Empty Train rows in window", std::to_string(c.missing));
                Help("Counts cover the recorded rows. Fill values come from the actual prepared table.");
            } else if (c.normalized) {
                Detail("Mean", Number(c.mean));
                Detail("Standard deviation", Number(c.deviation));
                Detail("Scale", Number(c.Scale()));
                Detail("Offset", Number(c.Offset()));
                Detail("Statistics", h.fitted ? "Measured" : "Configured", DebuggerBright());
                if (h.fitted) Detail("Fit rows", std::to_string(h.fitted));
                ImGui::TextWrapped("Output = input × scale + offset");
            } else
                ImGui::TextWrapped("No matching parameters for this column.");
        } else if (preparation_step_ == 1)
            Split(h, nullptr);
        else if (preparation_step_ == 0)
            Detail("Model inputs", std::to_string(h.width));
        else
            ImGui::TextWrapped(
                "Shuffling can change the batch position. Source membership is independent of the draw.");
        ImGui::Spacing();
        const bool match =
            !live && !runtime && current_graph && MatchStudioGraph(Recording(), current_graph(), selected.node).allowed;
        if (ui::SecondaryButton(ICON_FA_BUG "  Node Debug", match, "Requires the same project and graph revision.")) {
            // This is a recorded-node selection, not a request to follow
            // whichever canvas node happens to be selected on the next frame.
            SelectSection(StudioDebuggerSection::Model);
            section_view_[int(StudioDebuggerSection::Model)] = 3;
            SelectRecordedGraphNode(selected.node);
            if (!saved) {
                show_inspector_ = true;
                inspector_pending_ = true;
            }
        }
        Help("Focus this recorded node. Edited graphs cannot be matched by node number alone.");
        if (runtime || live)
            ImGui::TextWrapped("Open the saved training run to inspect this node.");
        else if (!match)
            ImGui::TextWrapped("Canvas navigation requires the matching recording and project.");
    };
    if (inspector) {
        inspect();
        return;
    }

    ImGui::BeginChild("##preparation", ImVec2(0, 0), false);
    Browse(h, preparation_row_, preparation_filter_);
    const auto* row = h.At(preparation_row_);
    if (!row) {
        ImGui::EndChild();
        return;
    }
    const bool side = ImGui::GetContentRegionAvail().x >= 600.f;
    const auto y = ImGui::GetCursorPosY();
    if (side) ImGui::BeginChild("##history", ImVec2(185.f, 248.f), false);
    ImGui::TextColored(DebuggerBright(), ICON_FA_CODE_BRANCH "  Row history");
    for (int i : {0, 2, 1, 3, 4}) {
        if (stages[i].node < 0) continue;
        if (i == 3) ImGui::Separator();
        ImGui::PushID(i);
        if (ui::GhostButton(stages[i].label, true, nullptr, i == preparation_step_, ui::ButtonSize::Small))
            preparation_step_ = i;
        Help(stages[i].help);
        ImGui::PopID();
    }
    if (h.split >= 0 && h.fill >= 0) {
        ImGui::TextDisabled(ICON_FA_CIRCLE_INFO "  How fit rows are chosen");
        Help("The pipeline assigns partitions before fitting, even when Fill appears first on the canvas.");
    }
    if (side) {
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginGroup();
    } else
        ImGui::Separator();
    const auto& step = stages[preparation_step_];
    ImGui::TextWrapped("%s #%d", step.label, step.node);
    Detail("Input", h.origin, DebuggerInfo());
    if (preparation_step_ == 1)
        Split(h, row);
    else if (preparation_step_ == 2 || preparation_step_ == 4) {
        if (preparation_step_ == 2)
            ImGui::TextWrapped("Compare source values with the prepared table. Select a column for details.");
        Columns(h, *row, preparation_step_, preparation_column_);
    } else {
        Detail("Partition", Part(row->part), PartColor(row->part));
        for (size_t j = 0; j < h.columns.size(); ++j)
            Detail(h.columns[j].name.c_str(),
                   preparation_step_ == 0 && row->missing[j] ? "Missing" : Number(row->values[j]));
    }
    if (side) {
        ImGui::EndGroup();
        ImGui::SetCursorPosY(std::max(y + 250.f, ImGui::GetCursorPosY()));
    }
    if (!inspector_beside_workspace_ && ImGui::CollapsingHeader("Inspector", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushID("inline");
        inspect();
        ImGui::PopID();
    }
    if (ImGui::CollapsingHeader("Materialization details")) details();
    Help("Recorded steps, execution times, work counts and reported memory budgets.");
    ImGui::EndChild();
}
} // namespace cyxwiz
