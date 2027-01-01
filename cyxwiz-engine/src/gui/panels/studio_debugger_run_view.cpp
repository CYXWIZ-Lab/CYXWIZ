#include "studio_debugger_panel.h"
#include "studio_sample_counts.h"
#include "studio_debugger_widgets.h"
#include "../ui_widgets.h"
#include "../../core/studio_recording.h"

#include "../../core/live_graph_compile.h"
#include "../../core/image_pipeline_preview.h"
#include "../node_editor.h"
#include "../appearance_settings.h"

#include "../../core/texture_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace {

using Mode = StudioDebuggerRunMode;
using State = StudioDebuggerStepState;

const char* Scope(Mode mode) {
    switch (mode) {
        case Mode::Preflight: return "Verify the graph, dataset, tensor shapes and training objective before running a model.";
        case Mode::LocalDebug: return "Inspect one isolated model step, from the selected input through the optimizer update.";
        case Mode::SmokeRun: return "Try a small number of real training batches on a temporary model. Validation and test stay separate.";
        case Mode::RuntimeTrace: return "Review training events and device activity already captured by the engine.";
        default: return "Compile the graph, check the data, try training batches, inspect a local step and review runtime evidence.";
    }
}

const char* StepHelp(const std::string& id) {
    if (id == "compile") return "Resolve connected nodes, layer dimensions and dataset roles.";
    if (id == "preflight") return Scope(Mode::Preflight);
    if (id == "pipeline") return "Read and transform one Train batch. Stop at the model input without changing any weights.";
    if (id == "smoke") return Scope(Mode::SmokeRun);
    if (id == "local_debug") return Scope(Mode::LocalDebug);
    return Scope(Mode::RuntimeTrace);
}

const StudioDebuggerStep* FindStep(const StudioDebuggerSnapshot& run, const char* id) {
    for (const auto& step : run.steps) if (step.id == id) return &step;
    return nullptr;
}

double Measurement(const DebugTraceRecord& t, const char* key, double fallback = -1.) {
    const auto i = t.payload.find(key);
    return i != t.payload.end() && i->is_number() ? i->get<double>() : fallback;
}

std::string Field(const DebugTraceRecord& t, const char* key) {
    const auto i = t.payload.find(key);
    return i != t.payload.end() && i->is_string() ? i->get<std::string>() : "";
}

const DebugTraceRecord* BatchRecord(const StudioDebuggerSnapshot& run, const char* phase, int index) {
    for (const auto& t : run.traces)
        if (t.phase == phase && Measurement(t, "batch") == index) return &t;
    return nullptr;
}

std::string Number(double x, const char* fmt = "%.5g") {
    if (!std::isfinite(x)) return "Non-finite";
    char text[64];
    std::snprintf(text, sizeof(text), fmt, x);
    return text;
}

std::string Time(double ms) { return ms < 0 ? "Unavailable" : Number(ms, "%.2f ms"); }

void Note(const std::string& text, ImVec4 color = DebuggerMuted()) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.f);
    ImGui::TextColored(color, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void PairRow(const char* key, const std::string& value, ImVec4 color = DebuggerBright()) {
    const auto text = value.empty() ? std::string("Unavailable") : value;
    Note(key);
    RightAlignOnLine(ImGui::CalcTextSize(text.c_str()).x + 1.f);
    Note(text, color);
}

void Heading(const char* icon, const char* name) {
    ImGui::TextColored(DebuggerAccentText(), "%s", icon);
    ImGui::SameLine();
    Note(name, DebuggerBright());
}

void ProgressBand(float ratio, ImVec4 color) {
    ImGui::PushStyleColor(ImGuiCol_FrameBg, DebuggerInputBg());
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, color);
    ImGui::ProgressBar(std::clamp(ratio, 0.f, 1.f), ImVec2(-1.f, 5.f), "");
    ImGui::PopStyleColor(2);
}

std::string ClassLabel(const SmokeRunResult& run, int i) {
    return i >= 0 && static_cast<size_t>(i) < run.classes.size() ? run.classes[i] : "Class " + std::to_string(i);
}

void DrawImage(uint32_t& texture, const SmokeImage& image, ImVec2 origin, float edge) {
    auto* draw = ImGui::GetWindowDrawList();
    if (!texture && image.preview) {
        const auto& picture = *image.preview;
        texture = TextureManager::Instance().CreateTextureFromUint8Data(
            picture.rgba.data(), picture.width, picture.height, 4);
    }
    draw->AddRectFilled(origin, {origin.x + edge, origin.y + edge}, DebuggerU32(DebuggerInputBg()), 6.f);
    if (texture && image.preview) {
        const auto& thumb = *image.preview;
        const float scale = edge / static_cast<float>(std::max(thumb.width, thumb.height));
        const float x = (edge - scale * thumb.width) / 2.f;
        const float y = (edge - scale * thumb.height) / 2.f;
        draw->AddImageRounded(static_cast<ImTextureID>(texture), {origin.x + x, origin.y + y},
                              {origin.x + edge - x, origin.y + edge - y}, {0,0}, {1,1}, IM_COL32_WHITE, 5.f);
    } else {
        draw->AddText({origin.x + 8, origin.y + 8}, DebuggerU32(DebuggerMuted()), "Missing");
    }
}

} // namespace

struct StudioDebuggerPanel::RunView {
    enum class Selection { Summary, Step, Batch, Image, Node };
    Selection selection = Selection::Summary;
    std::string step;
    int image = -1, page = 0, filter = 0, node = -1;
    bool plan = false;
    bool graph_recorded = false;
    uint64_t graph_version = 0;
    std::optional<StudioRecording> graph;
    std::array<uint32_t, 32> thumbnails{};
    ~RunView() {
        for (auto texture : thumbnails)
            if (texture) TextureManager::Instance().DeleteTexture(texture);
    }
    std::vector<int> path;
    bool branching = false;

    const StudioRecording& Graph(StudioDebuggerPanel& panel, bool recorded) {
        const uint64_t version = recorded ? panel.session_.graph_hash :
            panel.live_compile_ ? panel.live_compile_->GraphRevision() : 0;
        if (graph && graph_recorded == recorded && graph_version == version) return *graph;
        graph_recorded = recorded;
        graph_version = version;
        if (recorded) graph = StudioRecording::Decode(panel.session_.studio_graph);
        else graph = panel.current_graph ? panel.current_graph() : StudioRecording{};
        // Follow actual edges from Data Input. Never imply a sequence through
        // independent branches or turn a loop into an infinite trail.
        path.clear();
        branching = false;
        const auto root = std::find_if(graph->nodes.begin(),graph->nodes.end(), [](const RecordedNode& n) {
            return n.type == static_cast<int>(::gui::NodeType::DataInput);
        });
        if (root == graph->nodes.end()) return *graph;
        int current = root->id;
        while (path.size() < 7 && graph->Find(current) &&
               std::find(path.begin(),path.end(),current) == path.end()) {
            path.push_back(current);
            int next = -1;
            const auto* source = graph->Find(current);
            for (const auto& e : graph->edges) if (e[0] == current) {
                // The second DataLoader edge often sends labels to the loss.
                // Keep it on the recorded graph, outside the feature trail.
                const auto pin = std::find_if(source->pins.begin(),source->pins.end(),
                    [&](const auto& p) { return p[1] == e[1]; });
                const auto type = static_cast<::gui::PinType>(pin == source->pins.end() ? e[4] : (*pin)[2]);
                if (type != ::gui::PinType::Tensor && type != ::gui::PinType::Dataset) continue;
                if (next >= 0 && next != e[2]) { branching = true; break; }
                next = e[2];
            }
            if (branching || next < 0) break;
            current = next;
        }
        return *graph;
    }

    int evidence_batch = 0, evidence_row = 0, token = 0;
    void DrawRows(const nlohmann::json& recipe, int batch) {
        const auto& rows = recipe.at("rows");
        if (!rows.is_array() || rows.empty() || rows.size() > 32) return;
        const bool risk = recipe.contains("events");
        if (evidence_batch != batch) {
            evidence_batch = batch;
            evidence_row = token = 0;
            if (risk) for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i].value("event", false)) { evidence_row = static_cast<int>(i); break; }
        }
        const int n = static_cast<int>(rows.size());
        evidence_row = std::clamp(evidence_row, 0, n - 1);
        Heading(ICON_FA_LAYER_GROUP, recipe.at("kind").get_ref<const std::string&>().c_str());
        Note("Batch " + std::to_string(batch) + "   ·   Train   ·   Zero-based source rows");
        auto label = [&](int i) {
            const auto& row = rows.at(i);
            std::string name = "Row " + std::to_string(row.at("row").get<int64_t>());
            if (risk) name += "   t = " + Number(row.at("time").get<double>()) +
                             (row.at("event").get<bool>() ? "   Event" : "   Censored");
            return name;
        };
        // Validate all labels before entering a combo, including on older or partial recordings.
        std::vector<std::string> names;
        for (int i = 0; i < n; ++i) names.push_back(label(i));
        ImGui::SetNextItemWidth(std::min(280.f, ImGui::GetContentRegionAvail().x));
        if (ImGui::BeginCombo("##TrainRow", names[evidence_row].c_str())) {
            for (int i = 0; i < n; ++i) {
                ImGui::PushID(i);
                if (ImGui::Selectable(names[i].c_str(), i == evidence_row)) { evidence_row = i; token = 0; }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        const auto& row = rows.at(evidence_row);
        if (risk) {
            const auto events = recipe.at("events").get<int>();
            if (!events) {
                Note("No observed events. Inspection only. C-index is unavailable.", DebuggerWarning());
                return;
            }
            PairRow("Observed events", std::to_string(events));
            if (!row.at("event").get<bool>()) {
                Note("This row is censored. Select an event to see who was still at risk.");
                return;
            }
            PairRow("At risk", std::to_string(row.at("at_risk").get<int>()) + " of " + std::to_string(n));
            Note("Breslow ties include rows censored at the event time. Earlier exits are excluded.");
            const auto time = row.at("time").get<double>();
            for (int i=0; i<n; ++i) {
                const bool included = rows.at(i).at("time").get<double>() >= time;
                Note(names[i] + (included ? "   ·   At risk" : "   ·   Left earlier"),
                     included ? DebuggerSuccess() : DebuggerMuted());
            }
        } else if (row.contains("first")) {
            const auto span = row.value("range", std::string{});
            Note(span.empty() ? "Target " + std::to_string(row.at("first").get<int64_t>()) + " to " +
                std::to_string(row.at("last").get<int64_t>()) : span, DebuggerBright());
            Note("The prepared split assigned this window to Train. Source positions precede the forecast target.");
        } else if (recipe.contains("fields")) {
            Note(row.value("name", std::string{}), DebuggerBright());
            Note("Parts from the same draw. Lengths exclude padding.");
            for (const auto& field : recipe.at("fields")) {
                auto value = FormatShape(field.at("shape").get<std::vector<size_t>>());
                if (field.contains("lengths"))
                    value += "   ·   Length " + std::to_string(field.at("lengths").at(evidence_row).get<int>());
                PairRow(field.at("name").get_ref<const std::string&>().c_str(), value);
            }
        } else if (row.contains("input")) {
            const auto length = row.at("length").get<int>();
            const auto width = recipe.at("width").get<int>();
            const auto ignore = recipe.at("ignore").get<int64_t>();
            const auto& ids = row.at("input");
            const auto& labels = row.at("target");
            if (ids.empty() || ids.size() > 32 || ids.size() != labels.size()) return;
            PairRow("Real steps", std::to_string(length) + " of " + std::to_string(width));
            Note("Input to target. Ignored positions use " + std::to_string(ignore) + "." +
                 (width > 32 ? " Showing the first 32 positions." : ""));
            token = std::clamp(token, 0, static_cast<int>(ids.size()) - 1);
            for (int i=0; i<static_cast<int>(ids.size()); ++i) {
                auto cell = std::to_string(ids[i].get<int64_t>()) + " > " + std::to_string(labels[i].get<int64_t>());
                if (i) SameLineIfFits(ui::ButtonWidth(cell.c_str(),ui::ButtonSize::Small));
                ImGui::PushID(i);
                if (ui::GhostButton(cell.c_str(),true,nullptr,token==i)) token=i;
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect token %d and whether it contributes to the loss", i);
                ImGui::PopID();
            }
            const bool counted = labels[token].get<int64_t>() != ignore;
            PairRow(("Token " + std::to_string(token)).c_str(), counted ? "In loss" :
                    token >= length ? "Padding" : "Ignored", counted ? DebuggerSuccess() : DebuggerMuted());
        }
    }

    static void DrawContribution(const nlohmann::json& part) {
        if (part.contains("out"))
            Note("Prediction #" + std::to_string(part.at("producer").get<int>()) +
                "   OUT " + std::to_string(part.at("out").get<int>()) +
                " to IN " + std::to_string(part.at("in").get<int>()) +
                "   ·   Target IN " + std::to_string(part.at("target_pin").get<int>()));
        const auto target = part.value("target", std::string{});
        PairRow(target.empty() ? "Target" : target.c_str(), FormatShape(part.at("target_shape").get<std::vector<size_t>>()));
        const double raw = part.at("loss").get<double>(), weight = part.at("weight").get<double>();
        PairRow("Contribution", Number(raw) + " × " + Number(weight) + " = " + Number(raw * weight));
    }

    void DrawRecipe(StudioDebuggerPanel& panel, bool recorded) {
        if (!recorded) {
            const auto* cfg = panel.live_compile_ && panel.live_compile_->UpToDate() ? panel.live_compile_->Config() : nullptr;
            if (!cfg) return;
            if (cfg->losses.size() > 1) {
                if (BeginCard("Objectives")) {
                    Heading(ICON_FA_LAYER_GROUP, "Training objectives");
                    for (const auto& part : cfg->losses) {
                        const auto id = "Loss #" + std::to_string(part.node_id);
                        if (ui::LinkButton(id.c_str())) PickNode(panel,part.node_id,false);
                        SameLineIfFits(135);
                        Note(part.label + "   × " + Number(part.weight));
                    }
                    Note("Smoke checks every connected head in one backward pass and one temporary update per batch.");
                }
                EndCard();
            }
            if (cfg->is_time_series) Note("Only windows marked Train by the chronological split can enter Smoke.");
            if (cfg->sequence_batch.enabled) Note("Inspect token targets and excluded positions after a Train batch is prepared.");
            if (cfg->HasFields()) Note("Each connected input and target must come from the same source row.");
            if (cfg->loss_type == ::gui::NodeType::CoxLoss)
                Note("The complete Train cohort must fit one batch of up to 32. A smaller target never removes peers.");
            return;
        }
        const int batch = panel.smoke_batch_;
        const auto* input = BatchRecord(panel.session_, "SmokeRun.BatchInput", batch);
        const auto* loss = BatchRecord(panel.session_, "SmokeRun.Loss", batch);
        if (input && input->payload.contains("recipe")) {
            if (BeginCard("Recipe")) {
                try { DrawRows(input->payload.at("recipe"), batch); }
                catch (const nlohmann::json::exception&) { Note("Incomplete row evidence.", DebuggerWarning()); }
            }
            EndCard();
        }
        if (!loss || !loss->payload.contains("objectives")) return;
        if (BeginCard("Objectives")) {
            Heading(ICON_FA_LAYER_GROUP,"Training objectives");
            Note("Batch " + std::to_string(batch) + "   ·   Each loss is reduced separately before weighting.");
            try {
                for (const auto& part : loss->payload.at("objectives")) {
                    const int id = part.at("id").get<int>();
                    const auto link = "Loss #" + std::to_string(id);
                    if (ui::LinkButton(link.c_str())) PickNode(panel,id,true);
                    SameLineIfFits(120);
                    Note(part.at("label").get<std::string>(), DebuggerBright());
                    DrawContribution(part);
                }
                PairRow("Weighted total", Number(loss->payload.at("loss").get<double>()),DebuggerAccentText());
            } catch (const nlohmann::json::exception&) { Note("Incomplete objective evidence.", DebuggerWarning()); }
        }
        EndCard();
    }

    void PickNode(StudioDebuggerPanel& panel, int id, bool recorded) {
        if (recorded) {
            panel.SelectGraphNode(id);
            panel.replay_.playing = false;
            panel.MatchTraceLayer();
        } else {
            panel.selected_graph_node_ = panel.selected_trace_index_ = -1;
            panel.canvas_node_title_.clear();
            selection = Selection::Node;
            node = id;
        }
        panel.show_inspector_ = panel.inspector_pending_ = true;
    }
};

void StudioDebuggerPanel::RestoreRunView() {
    run_view_ = std::make_shared<RunView>();
    run_mode_ = session_.mode;
    check_pipeline_ = FindStep(session_, "pipeline") != nullptr;
    if (FindStep(session_, "smoke"))
        smoke_target_ = std::clamp(session_.smoke_result.requested_samples, 1, 128);
    smoke_batch_ = 1;
    selected_graph_node_ = -1;
    canvas_node_title_.clear();
    if (BatchRecord(session_, "SmokeRun.BatchInput", 1) || BatchRecord(session_, "DataPipeline.BatchInput", 1))
        run_view_->selection = RunView::Selection::Batch;
}

void StudioDebuggerPanel::ShowRunPlan() {
    SelectSection(StudioDebuggerSection::Overview);
    section_view_[0] = 0;
    run_view_ = std::make_shared<RunView>();
    run_view_->plan = !has_session_ || run_mode_ != session_.mode;
    if (!run_view_->plan && (BatchRecord(session_, "SmokeRun.BatchInput", 1) ||
                            BatchRecord(session_, "DataPipeline.BatchInput", 1)))
        run_view_->selection = RunView::Selection::Batch;
    selected_graph_node_ = selected_trace_index_ = -1;
    canvas_node_title_.clear();
    smoke_batch_ = 1;
}

void StudioDebuggerPanel::RenderRunSteps(const std::vector<StudioDebuggerStep>& steps) {
    if (steps.empty()) return;
    if (!run_view_) run_view_ = std::make_shared<RunView>();
    auto& view = *run_view_;
    const float space = 7.f, avail = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const float font = ImGui::GetTextLineHeight();
    const int columns = std::clamp(static_cast<int>((avail + space) / (8.25f * font + space)), 1, static_cast<int>(steps.size()));
    const float width = (avail + space) / columns - space;
    const float height = font * 2 + 23;
    ImGui::PushID("Workflow");
    for (int i = 0; i < static_cast<int>(steps.size()); ++i) {
        const auto& step = steps[i];
        const bool selected = step.state == State::Running ||
            (!run_in_progress_ && view.selection == RunView::Selection::Step && view.step == step.id);
        if (i % columns) ImGui::SameLine(0, space);
        const auto p = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton(step.id.c_str(), {width, height}) && !run_in_progress_) {
            selected_graph_node_ = selected_trace_index_ = -1;
            canvas_node_title_.clear();
            view.selection = RunView::Selection::Step;
            view.step = step.id;
            show_inspector_ = inspector_pending_ = true;
        }
        const bool hover = ImGui::IsItemHovered();
        if (hover && !run_in_progress_) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            ImGui::SetTooltip("%s\n%s", step.name.c_str(), StepHelp(step.id));
        auto* draw = ImGui::GetWindowDrawList();
        const ImVec2 end{p.x+width, p.y+height};
        draw->AddRectFilled(p, end, DebuggerU32(selected || hover ? DebuggerAccent() : DebuggerPanelBg(),
                                                selected ? .32f : hover ? .18f : 1.f), 6.f);
        const auto tone = DebuggerToneColor(StudioDebuggerStepStateTone(step.state));
        const bool done = step.state == State::Passed || step.state == State::Failed;
        const auto mark = done ? std::string(step.state == State::Passed ? ICON_FA_CHECK : ICON_FA_XMARK)
                               : std::to_string(i+1);
        const ImVec2 center{p.x + 19, p.y + height * .5f};
        draw->AddCircleFilled(center, 12, DebuggerU32(selected ? DebuggerAccent() : tone, selected ? .9f : .17f));
        draw->AddText({center.x - ImGui::CalcTextSize(mark.c_str()).x*.5f, center.y - font*.5f},
                      DebuggerU32(selected ? DebuggerBright() : tone), mark.c_str());
        const char* title = step.id == "pipeline" ? "Data check" : step.id == "runtime" ? "Runtime" :
                            step.id == "local_debug" ? "Local" : step.id == "smoke" ? "Smoke" : step.name.c_str();
        const char* state = step.state == State::Pending ? "Planned" : step.state == State::Warning ? "Review" :
                            step.state == State::Unsupported ? "Unavailable" : StudioDebuggerStepStateLabel(step.state);
        draw->PushClipRect(p, end, true);
        draw->AddText({p.x + 37, p.y + 9}, DebuggerU32(DebuggerBright()), title);
        draw->AddText({p.x + 37, p.y + 13 + font}, DebuggerU32(tone), state);
        draw->PopClipRect();
    }
    ImGui::PopID();
}

void StudioDebuggerPanel::RenderTrainingSubset(bool recorded) {
    const auto& result = session_.smoke_result;
    const auto* first = recorded ? BatchRecord(session_, "SmokeRun.BatchInput", 1) : nullptr;
    using studio_counts::Read;
    const auto train = first ? Read(first->payload, "train_samples", result.train_samples) : std::nullopt;
    const auto val = first ? Read(first->payload, "validation_samples") : std::nullopt;
    const auto test = first ? Read(first->payload, "test_samples") : std::nullopt;
    const auto held_out = studio_counts::Add(val, test);
    const auto total = studio_counts::Add(train, held_out);
    const int size = smoke_capability_.batch_size;
    const auto* cfg = !recorded && live_compile_ && live_compile_->UpToDate() ? live_compile_->Config() : nullptr;
    const bool risk_set = cfg && cfg->loss_type == ::gui::NodeType::CoxLoss;
    const auto count = first ? result.samples_seen : risk_set ? size :
        size > 0 ? ((static_cast<std::int64_t>(smoke_target_) + size - 1) / size) * size : 0;
    auto& view = *run_view_;
    const auto showBatch = [&](int batch) {
        view.selection = RunView::Selection::Batch;
        selected_graph_node_ = selected_trace_index_ = -1;
        canvas_node_title_.clear();
        smoke_batch_ = batch;
        show_inspector_ = inspector_pending_ = true;
    };
    if (BeginCard("TrainSubset")) {
        Heading(ICON_FA_LAYER_GROUP, "Training subset");
        RightAlignOnLine(214.f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(DebuggerMuted(), "Sample target");
        SameLineIfFits(75);
        ui::NumberField("##SmokeTarget", &smoke_target_, 1, 128, 0, 72.f,
                        "Request 1 to 128 Train samples. Each batch stays intact. Drop last may exclude the final batch.");
        const bool edited = first && smoke_target_ != result.requested_samples;
        if (edited) Note("Next run target changed. Results below use target " + std::to_string(result.requested_samples) + ".", DebuggerWarning());
        ImGui::Spacing();
        std::vector<std::uint64_t> batches;
        std::string parts;
        if (first) {
            for (const auto& t : session_.traces) {
                if (t.phase != "SmokeRun.BatchInput") continue;
                const auto n = Read(t.payload, "samples").value_or(0);
                batches.push_back(n);
                if (batches.size() <= 4) parts += (parts.empty() ? "" : " + ") + std::to_string(n);
            }
            if (batches.size() > 1 && std::all_of(batches.begin(), batches.end() - 1,
                    [&](std::uint64_t n) { return n == batches.front(); })) {
                const bool short_last = batches.back() != batches.front();
                const size_t whole = batches.size() - (short_last ? 1 : 0);
                parts = (whole > 1 ? std::to_string(whole) + " × " : "") + std::to_string(batches.front());
                if (short_last) parts += " + " + std::to_string(batches.back());
            } else if (batches.size() > 4) {
                const auto range = std::minmax_element(batches.begin(), batches.end());
                parts = std::to_string(*range.first) + " to " + std::to_string(*range.second);
            }
        }
        const bool split = total.has_value();
        const int columns = ImGui::GetContentRegionAvail().x > 386 ? 3 : 1;
        if (ImGui::BeginTable("SubsetMetrics", columns, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings)) {
            const auto metric = [](const char* name, const std::string& value, const std::string& detail) {
                ImGui::TableNextColumn();
                Note(name);
                Note(value, DebuggerBright());
                Note(detail, DebuggerFaint());
            };
            metric(first ? "Checked examples" : "Batch limit",
                   first ? std::to_string(count) + (train && *train > 0 ? " of " + std::to_string(*train) : "") :
                       size > 0 ? "Up to " + std::to_string(count) : "Pending",
                   first ? Field(*first, "source_kind") : "Train only");
            metric("Batch sizes", first ? parts : size > 0 ? std::to_string(size) : "From graph",
                   first ? (batches.size() == 1 ? "One batch" : "Examples per batch") : "Up to 32 each");
            metric("Held out", split ? std::to_string(*held_out) : first ? "Unmeasured" : "From split", "Validation and test");
            ImGui::EndTable();
        }
        ImGui::Spacing();
        if (split && *total > 0) {
            const auto origin = ImGui::GetCursorScreenPos();
            const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
            ImGui::Dummy({width,7});
            float start = origin.x;
            const std::uint64_t counts[] = {*train, *val, *test};
            const char* names[] = {"Train", "Validation", "Test"};
            const ImVec4 colors[] = {DebuggerSuccess(), DebuggerInfo(), DebuggerWarning()};
            for (int i = 0; i < 3; ++i) {
                const float end = start + width * (static_cast<float>(counts[i]) / static_cast<float>(*total));
                if (end > start)
                    ImGui::GetWindowDrawList()->AddRectFilled({start,origin.y},{end,origin.y+7},DebuggerU32(colors[i]),2.f);
                start = end;
                const std::string title = std::string(ICON_FA_CIRCLE "  ") + names[i] + "  " + std::to_string(counts[i]);
                if (i) SameLineIfFits(ImGui::CalcTextSize(title.c_str()).x + 4, 15);
                Note(title, colors[i]);
            }
            const auto seed = Read(first->payload, "split_seed");
            RightAlignOnLine(100.f);
            Note(first->payload.contains("chronological") ? "Chronological" :
                 seed ? "Seed " + std::to_string(*seed) : "Supplied files");
            if (first->payload.contains("drop_last")) Note("Drop last is on. Incomplete Train batches are excluded.");
        }
        if (!first) {
            Note("The run measures available Train samples after splitting and exclusions. Only whole batches are checked.");
        } else {
            if (count < result.requested_samples && result.success) Note("Limited by available Train batches.");
            if (count > result.requested_samples) Note("Rounded up to keep the last batch intact.");
            ImGui::Spacing();
            for (int i = 1; i <= static_cast<int>(batches.size()); ++i) {
                const auto label = "Batch " + std::to_string(i) + "   " + std::to_string(batches[i-1]);
                if (i > 1) SameLineIfFits(ui::ButtonWidth(label.c_str(), ui::ButtonSize::Small));
                if (ui::GhostButton(label.c_str(), true, nullptr, view.selection == RunView::Selection::Batch && smoke_batch_ == i))
                    showBatch(i);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect %llu Train samples, shapes, loss, gradients and timing",
                    static_cast<unsigned long long>(batches[i-1]));
            }
            SameLineIfFits(136);
            if (ui::LinkButton("Open in Data")) SelectSection(StudioDebuggerSection::Data);
        }
    }
    EndCard();
}

void StudioDebuggerPanel::RenderRunGallery() {
    const auto& result = session_.smoke_result;
    if (result.images.empty()) {
        const auto* input = BatchRecord(session_, "SmokeRun.BatchInput", 1);
        if (session_.run_id != current_run_id_ && input && Field(*input, "source_kind") == "Training images")
            Note("No image previews in this recording. Batch measurements are still available.");
        return;
    }
    auto& view = *run_view_;
    if (BeginCard("FirstBatchGallery")) {
        const auto& images = result.images;
        const auto wrong = std::count_if(images.begin(), images.end(), [](const auto& i) { return i.label != i.predicted; });
        Heading(ICON_FA_IMAGE, "Training images");
        RightAlignOnLine(254);
        const std::string all = "All " + std::to_string(images.size());
        const std::string mistakes = "Misclassified " + std::to_string(wrong);
        const char* labels[] = {all.c_str(), mistakes.c_str()};
        const int previous = view.filter;
        SubViewSelector("ShowImages", labels, 2, &view.filter);
        if (previous != view.filter) {
            view.page = 0;
            view.image = -1;
            view.selection = RunView::Selection::Batch;
            smoke_batch_ = 1;
        }
        Note("Train · Batch 1     " + std::to_string(images.size() - wrong) + " of " + std::to_string(images.size()) +
             " correct     ·     " + (session_.run_id == current_run_id_ ? "Source images before transforms" :
                                                                           "Saved previews before transforms"));
        const float avail = ImGui::GetContentRegionAvail().x;
        const int columns = std::clamp(static_cast<int>(avail / 89), 1, 8);
        const int per = columns * 2;
        const int count = static_cast<int>(view.filter ? wrong : images.size());
        const int pages = std::max(1, (count + per - 1) / per);
        view.page = std::clamp(view.page, 0, pages - 1);
        const float tile = std::clamp((avail + 8) / columns - 8, 42.f, 136.f);
        int index = 0;
        for (int i = 0; i < static_cast<int>(images.size()); ++i) {
            const auto& item = images[i];
            const bool correct = item.label == item.predicted;
            if (correct && view.filter) continue;
            const int place = index++ - view.page * per;
            if (place < 0 || place >= per) continue;
            if (place % columns) ImGui::SameLine(0,8);
            ImGui::PushID(i);
            const auto p = ImGui::GetCursorScreenPos();
            const float h = tile + 2 * ImGui::GetTextLineHeight() + 10;
            if (ImGui::InvisibleButton("image", {tile,h})) {
                view.image = i;
                view.selection = RunView::Selection::Image;
                canvas_node_title_.clear();
                selected_graph_node_ = selected_trace_index_ = -1;
                show_inspector_ = inspector_pending_ = true;
            }
            const auto label = ClassLabel(result, item.label);
            auto* draw = ImGui::GetWindowDrawList();
            const bool selected = view.selection == RunView::Selection::Image && view.image == i;
            if (selected || ImGui::IsItemHovered())
                draw->AddRectFilled({p.x-2,p.y-2}, {p.x+tile+2,p.y+h}, DebuggerU32(DebuggerAccent(), selected ? .55f : .26f), 6);
            DrawImage(view.thumbnails[i], item, p, tile);
            draw->AddCircleFilled({p.x+tile-13,p.y+13}, 11, DebuggerU32(DebuggerInputBg()));
            draw->AddText({p.x+tile-20,p.y+5}, DebuggerU32(correct ? DebuggerSuccess() : DebuggerWarning()),
                          correct ? ICON_FA_CHECK : ICON_FA_XMARK);
            draw->PushClipRect(p,{p.x+tile,p.y+h},true);
            draw->AddText({p.x+4,p.y+tile+4},DebuggerU32(DebuggerBright()),label.c_str());
            draw->AddText({p.x+4,p.y+tile+5+ImGui::GetTextLineHeight()}, DebuggerU32(DebuggerMuted()),
                          ("#" + std::to_string(item.row)).c_str());
            draw->PopClipRect();
            if (ImGui::IsItemHovered()) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SetTooltip("Row %zu · %s\nPredicted %s. Click for scores.", item.row, label.c_str(),
                                  ClassLabel(result,item.predicted).c_str());
            }
            ImGui::PopID();
        }
        if (!count) Note("No misclassified images in this batch.", DebuggerSuccess());
        Note(ICON_FA_CHECK "  Correct", DebuggerSuccess());
        SameLineIfFits(154);
        Note(ICON_FA_XMARK "  Misclassified", DebuggerWarning());
        RightAlignOnLine(160);
        if (ui::GhostButton(ICON_FA_ARROW_LEFT "##prev", view.page > 0)) --view.page;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Previous images");
        ImGui::SameLine();
        ImGui::Text("%d / %d", view.page + 1, pages);
        ImGui::SameLine();
        if (ui::GhostButton(ICON_FA_ARROW_RIGHT "##next", view.page + 1 < pages)) ++view.page;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Next images");
    }
    EndCard();
}

void StudioDebuggerPanel::RenderRunReadiness(bool recorded) {
    if (BeginCard("DataReadiness")) {
        Heading(ICON_FA_CHECK_DOUBLE, "Readiness checks");
        ImGui::Spacing();
        const auto* compile = recorded ? FindStep(session_, "compile") : nullptr;
        const auto* pre = recorded ? FindStep(session_, "preflight") : nullptr;
        const auto row = [](const char* title, const StudioDebuggerStep* step) {
            PairRow(title, step ? StudioDebuggerStepStateLabel(step->state) : "Planned",
                    step ? DebuggerToneColor(StudioDebuggerStepStateTone(step->state)) : DebuggerMuted());
        };
        row("Graph and dataset roles", compile);
        row("Shapes, labels and objective", pre);
        if (pre && !pre->detail.empty()) Note(pre->detail);
        if (recorded && !session_.preflight.issues.empty() && ui::LinkButton("Review findings"))
            SelectSection(StudioDebuggerSection::Diagnostics);
    }
    EndCard();
    if (run_mode_ != Mode::Preflight) return;
    const auto* check = recorded ? FindStep(session_, "pipeline") : nullptr;
    if (!smoke_capability_.image_pipeline && !check) return;
    if (BeginCard("DataPipeline")) {
        Heading(ICON_FA_LAYER_GROUP, "Data Pipeline Check");
        RightAlignOnLine(178);
        ImGui::BeginDisabled(!smoke_capability_.image_pipeline);
        if (ui::ToggleChip("##Pipeline", "Include in run", check_pipeline_ ? "On" : "Off",
                           check_pipeline_, DebuggerU32(DebuggerSuccess()))) {
            check_pipeline_ = !check_pipeline_;
            run_view_->plan = true;
            run_view_->selection = RunView::Selection::Summary;
            run_view_->graph.reset();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Prepare one image batch from Train and stop before the first layer.");
        ImGui::EndDisabled();
        Note(StepHelp("pipeline"));
        ImGui::Spacing();
        std::string failure;
        if (check) for (const auto& t : session_.traces)
            if (t.phase == "DataPipeline" && t.status == "failed") failure = Field(t,"stage");
        bool reached = check && (check->state == State::Passed || !failure.empty());
        for (const auto* name : {"Read and split", "Decode and transform", "Build batch"}) {
            const bool error = failure == name;
            PairRow(name, error ? "Failed" : reached ? "Passed" : check ? "Not run" : check_pipeline_ ? "Planned" : "Off",
                    error ? DebuggerDanger() : reached ? DebuggerSuccess() : DebuggerMuted());
            if (error) reached = false;
        }
        if (check) {
            if (const auto* input = BatchRecord(session_, "DataPipeline.BatchInput",1)) {
                ImGui::Spacing();
                PairRow("Train samples", Number(Measurement(*input, "train_samples")));
                PairRow("Prepared inputs", FormatShape(input->input_shape));
                PairRow("Targets", FormatShape(input->output_shape));
                if (input->node_id >= 0 && ui::LinkButton("Inspect Data Input"))
                    run_view_->PickNode(*this,input->node_id,true);
            }
            Note(check->detail);
            if (ui::LinkButton("Inspect in Data")) SelectSection(StudioDebuggerSection::Data);
        }
    }
    EndCard();
}

bool StudioDebuggerPanel::RenderRunSummary() {
    if (!run_view_) run_view_ = std::make_shared<RunView>();
    auto& view = *run_view_;
    const bool recorded = has_session_ && !view.plan && session_.mode == run_mode_;
    const auto plan = PlanStudioDebuggerSteps(run_mode_, smoke_capability_known_ ? smoke_capability_ :
        SmokeCapability{true, {}, {}}, check_pipeline_ && smoke_capability_.image_pipeline);
    const auto& steps = recorded ? session_.steps : plan;
    const bool smoke = run_mode_ == Mode::SmokeRun || run_mode_ == Mode::FullWorkflow;
    const bool unavailable = recorded ? FindStep(session_, "smoke") && FindStep(session_, "smoke")->state == State::Unsupported
                                      : smoke_capability_known_ && !smoke_capability_.supported;
    ImGui::Spacing();
    CardHeading(StudioDebuggerRunModeLabel(run_mode_));
    SameLineIfFits(155);
    if (recorded) {
        DebuggerStatusPill(StudioDebuggerOutcomeLabel(session_.outcome), StudioDebuggerOutcomeTone(session_.outcome));
        const auto& run = session_;
        RightAlignOnLine(173.f);
        Note(std::string(run.run_id == current_run_id_ ? "" : "Saved · ") + run.graph_domain + "  " +
             Number(run.duration_seconds, "%.2f s"));
    } else DebuggerStatusPill("Run plan",DebuggerTone::Info);
    Note(Scope(run_mode_));
    ImGui::Spacing();
    if (run_mode_ != Mode::RuntimeTrace) RenderRunSteps(steps);
    ImGui::Spacing();
    if (recorded && !session_.failure_summary.empty()) Note(session_.failure_summary, DebuggerDanger());
    if (smoke && unavailable) {
        Note(run_mode_ == Mode::FullWorkflow ? "Smoke check skipped" : "Smoke Run unavailable", DebuggerWarning());
        Note(recorded ? FindStep(session_,"smoke")->detail : smoke_capability_.reason + " " + smoke_capability_.alternative);
        if (ui::LinkButton("Open Preflight")) { run_mode_ = Mode::Preflight; ShowRunPlan(); return false; }
    }
    if (smoke && !unavailable && (!recorded || BatchRecord(session_, "SmokeRun.BatchInput", 1))) {
        RenderTrainingSubset(recorded);
        if (recorded) RenderRunGallery();
    }
    if (smoke || run_mode_ == Mode::LocalDebug || run_mode_ == Mode::Preflight)
        view.DrawRecipe(*this, recorded);
    if (run_mode_ == Mode::Preflight) RenderRunReadiness(recorded);
    if (run_mode_ == Mode::LocalDebug || run_mode_ == Mode::FullWorkflow) {
        if (BeginCard("LocalResult")) {
            Heading(ICON_FA_BUG, "Local Debug");
            const auto* local = recorded ? FindStep(session_, "local_debug") : nullptr;
            if (local) {
                RightAlignOnLine(142);
                DebuggerStatusPill(StudioDebuggerStepStateLabel(local->state), StudioDebuggerStepStateTone(local->state));
            }
            if (recorded && session_.has_debug_result) {
                const auto& d = session_.debug_result;
                Note(d.input_description);
                PairRow("Loss", d.loss_finite ? Number(d.loss_value) : "Unavailable");
                if (d.params_with_grad || d.params_missing_grad)
                    PairRow("Parameters with gradients", std::to_string(d.params_with_grad) + " of " +
                            std::to_string(d.params_with_grad + d.params_missing_grad));
                else PairRow("Parameters with gradients", "None recorded", DebuggerMuted());
                if (d.success) {
                    PairRow("Forward", Time(d.forward_total_ms));
                    PairRow("Backward", Time(d.backward_total_ms));
                    PairRow("Optimizer", Time(d.optimizer_step_ms));
                }
                if (ui::LinkButton("Inspect layers")) SelectSection(StudioDebuggerSection::Model);
            } else if (!recorded && !smoke_capability_.local_refusal.empty()) {
                Note(smoke_capability_.local_refusal, DebuggerWarning());
                if (ui::LinkButton("Review in Preflight")) { run_mode_ = Mode::Preflight; ShowRunPlan(); }
            } else Note(local ? local->detail : "Uses the selected input when supported. A synthetic fallback is identified in the result.");
        }
        EndCard();
    }
    if (run_mode_ == Mode::RuntimeTrace || run_mode_ == Mode::FullWorkflow) {
        if (BeginCard("RuntimeEvidence")) {
            Heading(ICON_FA_CHART_LINE, "Runtime evidence");
            const auto* runtime = recorded ? FindStep(session_, "runtime") : nullptr;
            const auto& trace = session_.training_trace;
            if (!runtime) Note(Scope(Mode::RuntimeTrace));
            else if (!runtime->detail.empty())
                Note(trace.available ? "At check time · " + runtime->detail : runtime->detail);
            if (runtime && trace.available) {
                PairRow("Attached training run",trace.run_id);
                PairRow("Recent events",std::to_string(trace.recent_events.size()));
                PairRow("Data loader events",std::to_string(trace.loader_events.size()));
                PairRow("Device transfers",trace.transfer_event_count ? std::to_string(trace.transfer_event_count) : "None recorded");
                PairRow("Synchronization",trace.synchronization_event_count ? std::to_string(trace.synchronization_event_count) : "None recorded");
                if (ui::LinkButton("Open timeline")) SelectSection(StudioDebuggerSection::Runtime);
            }
        }
        EndCard();
    }
    const auto& graph = view.Graph(*this,recorded);
    if (run_mode_ != Mode::RuntimeTrace && !view.path.empty()) {
        if (BeginCard("GraphPath")) {
            Heading(ICON_FA_LAYER_GROUP, "Graph path");
            RightAlignOnLine(140);
            const auto label = std::to_string(graph.nodes.size()) + " nodes  " ICON_FA_ARROW_RIGHT;
            if (ui::LinkButton(label.c_str())) {
                show_outline_ = true;
                compact_pane_ = CompactPane::Outline;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show all nodes in the graph outline");
            bool first = true;
            for (const int id : view.path) {
                const auto* node = graph.Find(id);
                if (!node) continue;
                const auto name = node->name.empty() ? "Node " + std::to_string(id) : node->name;
                const auto text = std::string(::gui::NodeIconFor(::gui::IconPack::FontAwesome,
                    static_cast<::gui::NodeType>(node->type))) + "  " + name;
                if (!first) {
                    SameLineIfFits(ui::ButtonWidth(text.c_str(),ui::ButtonSize::Small) + 36);
                    ImGui::TextColored(DebuggerFaint(), ICON_FA_CHEVRON_RIGHT);
                    ImGui::SameLine();
                }
                ImGui::PushID(id);
                if (ui::GhostButton(text.c_str(),true,nullptr,recorded ? selected_graph_node_ == id :
                                    view.selection == RunView::Selection::Node && view.node == id))
                    view.PickNode(*this,id,recorded);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect %s #%d",name.c_str(),id);
                ImGui::PopID();
                first = false;
            }
            if (view.branching) Note("This path branches. Inspect the node to see its connections.");
        }
        EndCard();
    }
    if (recorded) {
        const auto line = BuildStudioDebuggerStatusLine(session_, true, false, {}, 0);
        const auto count = [](size_t n, const char* one, const char* many) {
            return std::to_string(n) + " " + (n == 1 ? one : many);
        };
        Note(count(line.counts.traces,"trace","traces") + "    " + count(line.counts.errors,"error","errors") +
             "    " + count(line.counts.warnings,"warning","warnings") + "    " + count(line.counts.fixes,"fix","fixes"));
    }
    return recorded;
}

void StudioDebuggerPanel::RenderRunOutline() {
    if (!run_view_) run_view_ = std::make_shared<RunView>();
    auto& view = *run_view_;
    const bool recorded = has_session_ && !view.plan && !run_in_progress_;
    const auto& graph = view.Graph(*this,recorded);
    Heading(ICON_FA_LIST, "Graph outline");
    Note(std::to_string(graph.nodes.empty() && recorded ? view_graph_layout_.nodes.size() : graph.nodes.size()) +
         (recorded ? " recorded nodes" : " canvas nodes"));
    ImGui::Spacing();
    const auto pack = static_cast<::gui::IconPack>(::gui::NodeIconPack());
    const auto row = [&](int id, int type, const std::string& name) {
        const auto p = ImGui::GetCursorScreenPos();
        const auto width = std::max(1.f, ImGui::GetContentRegionAvail().x);
        const auto height = ImGui::GetTextLineHeight() + 16.f;
        ImGui::PushID(id);
        if (ImGui::InvisibleButton("node", {width,height}) && !run_in_progress_) {
            view.PickNode(*this,id,recorded);
        }
        auto* draw = ImGui::GetWindowDrawList();
        const bool active = recorded ? selected_graph_node_ == id :
                            view.selection == RunView::Selection::Node && view.node == id;
        if (active || ImGui::IsItemHovered())
            draw->AddRectFilled(p, {p.x+width, p.y+height}, DebuggerU32(DebuggerAccent(), active ? .3f : .13f), 6);
        const auto tag = "#" + std::to_string(id);
        const float tx = p.x+width-ImGui::CalcTextSize(tag.c_str()).x-6;
        const char* icon = type < 0 ? ICON_FA_LAYER_GROUP : ::gui::NodeIconFor(pack,static_cast<::gui::NodeType>(type));
        auto* font = type < 0 ? nullptr : ::gui::NodeIconFont(pack);
        draw->AddText(font ? font : ImGui::GetFont(), ImGui::GetFontSize(), {p.x+5,p.y+8},
                      DebuggerU32(active ? DebuggerBright() : DebuggerAccentText()),icon);
        draw->AddText({tx,p.y+8}, DebuggerU32(DebuggerFaint()),tag.c_str());
        draw->PushClipRect(p,{tx-3,p.y+height},true);
        draw->AddText({p.x+30,p.y+8}, DebuggerU32(active ? DebuggerBright() : DebuggerText()),name.c_str());
        draw->PopClipRect();
        if (!run_in_progress_ && ImGui::IsItemHovered()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip("Inspect %s %s\n%s",name.c_str(),tag.c_str(),recorded ? "Recorded graph" : "Current canvas");
        }
        ImGui::PopID();
    };
    for (const auto& n : graph.nodes) row(n.id,n.type,n.name);
    if (graph.nodes.empty() && recorded) for (const auto& n : view_graph_layout_.nodes) row(n.id,-1,n.name);
    ImGui::Spacing();
    Note(ICON_FA_CIRCLE_INFO "  Debug checks leave the trained model unchanged.");
}

bool StudioDebuggerPanel::RenderRunInspectorDetails() {
    if (!run_view_) return false;
    if (selected_graph_node_ >= 0 && has_session_ && !run_view_->plan && session_.mode == run_mode_ &&
        selected_trace_index_ < 0) {
        const auto* loss = BatchRecord(session_, "SmokeRun.Loss", smoke_batch_);
        if (loss && loss->payload.contains("objectives")) {
            try {
                for (const auto& part : loss->payload.at("objectives")) {
                    if (part.at("id").get<int>() != selected_graph_node_) continue;
                    RenderInspectorHeader();
                    Note("Batch " + std::to_string(smoke_batch_) + "   ·   Recorded objective");
                    RunView::DrawContribution(part);
                    PairRow("Weighted total", Number(loss->payload.at("loss").get<double>()), DebuggerAccentText());
                    return true;
                }
            } catch (const nlohmann::json::exception&) {
                Note("Incomplete objective evidence.", DebuggerWarning());
                return true;
            }
        }
    }
    if (selected_graph_node_ >= 0 || !canvas_node_title_.empty()) return false;
    auto& view = *run_view_;
    const bool recorded = has_session_ && !view.plan;
    const auto& result = session_.smoke_result;
    const bool image = recorded && view.selection == RunView::Selection::Image && view.image >= 0 &&
        view.image < static_cast<int>(result.images.size());
    const auto* batch = recorded && view.selection == RunView::Selection::Batch
        ? BatchRecord(session_, "SmokeRun.BatchInput", smoke_batch_) : nullptr;
    const auto* pipeline = recorded && view.selection == RunView::Selection::Batch
        ? BatchRecord(session_, "DataPipeline.BatchInput", 1) : nullptr;
    ImGui::BeginChild("RunDetails");
    ImGui::Spacing();
    if (image) {
        const auto& item = result.images[view.image];
        const bool correct = item.label == item.predicted;
        Heading(ICON_FA_IMAGE, "Image inspector");
        Note("Train · Batch 1 · Row " + std::to_string(item.row));
        const float edge = std::max(1.f,std::min(180.f, ImGui::GetContentRegionAvail().x));
        const auto p = ImGui::GetCursorScreenPos();
        ImGui::Dummy({edge,edge});
        DrawImage(view.thumbnails[view.image], item, p, edge);
        Note(item.source);
        DebuggerStatusPill(correct ? "Correct" : "Misclassified", correct ? DebuggerTone::Success : DebuggerTone::Warning);
        PairRow("Label",ClassLabel(result,item.label));
        PairRow("Predicted",ClassLabel(result,item.predicted));
        ImGui::Spacing();
        Heading(ICON_FA_CHART_LINE, "Class probabilities");
        for (int i = 0; i < static_cast<int>(item.probabilities.size()); ++i) {
            const auto prob = item.probabilities[i];
            PairRow(ClassLabel(result,i).c_str(),Number(prob * 100,"%.2f%%"));
            ProgressBand(prob,i == item.predicted ? DebuggerAccent() : DebuggerInfo());
        }
        Note("Scores come from the transformed input. The preview shows the source before transforms.");
        if (ui::LinkButton("Return to Batch 1")) {
            smoke_batch_ = 1;
            view.selection = RunView::Selection::Batch;
        }
    } else if (batch || pipeline) {
        const auto& input = pipeline ? *pipeline : *batch;
        const auto* loss = BatchRecord(session_, "SmokeRun.Loss", smoke_batch_);
        const auto* grad = BatchRecord(session_, "SmokeRun.Backward", smoke_batch_);
        Heading(ICON_FA_LAYER_GROUP, ("Batch " + std::to_string(smoke_batch_)).c_str());
        RightAlignOnLine(86);
        DebuggerStatusPill("Train", DebuggerTone::Success);
        Note(Number(Measurement(input, "samples")) + " examples from the training split");
        if (const auto* first = pipeline ? pipeline : BatchRecord(session_, "SmokeRun.BatchInput",1))
            Note(Field(*first,"device"));
        if ((loss && loss->status == "failed") || (grad && grad->status == "failed"))
            Note("This batch failed. Check Issues for details.", DebuggerDanger());
        ImGui::Spacing();
        if (BeginCard("BatchShapes")) {
            CardHeading("Tensor shapes");
            if (input.input_shape.empty() && input.payload.contains("recipe"))
                Note("See Paired inputs for each field and its lengths.");
            else {
                PairRow("Inputs", FormatShape(input.input_shape));
                PairRow("Targets", FormatShape(input.output_shape));
            }
            if (loss) PairRow("Predictions", FormatShape(loss->input_shape));
        }
        EndCard();
        ImGui::Spacing();
        if (pipeline) {
            Note("Stopped at the model input. No forward pass, gradients or optimizer update.");
        } else {
            Heading(ICON_FA_CHART_LINE, "Measurements");
            PairRow("Batch loss",loss && loss->payload.contains("loss") && loss->payload["loss"].is_number()
                                  ? Number(Measurement(*loss,"loss")) : "Unavailable");
            if (loss && Measurement(*loss,"accuracy") >= 0)
                PairRow("Accuracy",Number(100*Measurement(*loss,"accuracy"),"%.1f%%"));
            if (loss) Note(Field(*loss,"loss_note"));
            if (grad) {
                PairRow("Gradient tensors",Number(Measurement(*grad,"gradient_tensor_count")));
                PairRow("Zero gradients",Number(Measurement(*grad,"zero_gradient_tensor_count")));
                PairRow("Maximum L2 norm",Number(Measurement(*grad,"max_gradient_l2_norm")));
            } else Note("No backward capture for this batch.",DebuggerWarning());
            ImGui::Spacing();
            Heading(ICON_FA_CLOCK_ROTATE_LEFT, "Host elapsed time");
            PairRow("Read and transform",Time(input.duration_ms));
            PairRow("Forward",loss ? Time(Measurement(*loss,"forward_duration_ms")) : "Unavailable");
            PairRow("Loss",loss ? Time(loss->duration_ms) : "Unavailable");
            PairRow("Backward",grad ? Time(grad->duration_ms) : "Unavailable");
            PairRow("Optimizer",grad ? Time(Measurement(*grad,"optimizer_step_duration_ms")) : "Unavailable");
        }
        if (ui::LinkButton("Open batch details")) SelectSection(StudioDebuggerSection::Data);
    } else if (view.selection == RunView::Selection::Step) {
        const auto* step = recorded ? FindStep(session_,view.step.c_str()) : nullptr;
        const auto plan = PlanStudioDebuggerSteps(run_mode_,smoke_capability_,check_pipeline_);
        if (!step) for (const auto& s : plan) if (s.id == view.step) step = &s;
        if (step) {
            Heading(ICON_FA_LIST_CHECK, step->name.c_str());
            DebuggerStatusPill(recorded || step->state == State::Unsupported ? StudioDebuggerStepStateLabel(step->state) : "Planned",
                                recorded || step->state == State::Unsupported ? StudioDebuggerStepStateTone(step->state) : DebuggerTone::Info);
            Note(StepHelp(step->id));
            ImGui::Spacing();
            if (recorded && step->seconds > 0) PairRow("Elapsed", Time(step->seconds * 1000));
            Note(step->detail,DebuggerBright());
            if (recorded && step->id == "smoke" && result.batches_seen) {
                PairRow("Batches",std::to_string(result.batches_seen));
                PairRow("Average loss",Number(result.average_loss));
            }
            if (recorded && (step->id == "pipeline" || step->id == "smoke") && ui::LinkButton("Inspect batches"))
                SelectSection(StudioDebuggerSection::Data);
        }
    } else if (view.selection == RunView::Selection::Node && view.graph) {
        if (const auto* node = view.graph->Find(view.node)) {
            Heading(ICON_FA_LAYER_GROUP,node->name.c_str());
            PairRow("Node", "#" + std::to_string(node->id));
            PairRow("Pins",std::to_string(node->pins.size()));
            for (const auto& edge : view.graph->edges) {
                const bool upstream = edge[2] == node->id;
                if (upstream || edge[0] == node->id)
                    if (const auto* neighbor = view.graph->Find(upstream ? edge[0] : edge[2]))
                        PairRow(upstream ? "From" : "To", neighbor->name + " #" + std::to_string(neighbor->id));
            }
            Note("Run a check to collect findings for this node.");
        }
    } else {
        Heading(ICON_FA_CIRCLE_INFO, recorded ? "Run details" : "Run plan");
        Note(Scope(run_mode_));
        ImGui::Spacing();
        if (recorded) {
            const auto line = BuildStudioDebuggerStatusLine(session_, true, false, {}, 0);
            PairRow("Domain", session_.graph_domain);
            PairRow("Nodes", std::to_string(session_.node_count));
            PairRow("Connections", std::to_string(session_.link_count));
            PairRow("Elapsed", Number(session_.duration_seconds,"%.3f s"));
            Note(line.backend);
            Note(line.provenance);
            Note(line.summary);
        } else if (live_compile_ && live_compile_->UpToDate() && live_compile_->Config()) {
            const auto& cfg = *live_compile_->Config();
            PairRow("Dataset",cfg.dataset_name);
            PairRow("Model layers",std::to_string(cfg.layers.size()));
            PairRow("Batch size",std::to_string(cfg.batch_size));
        }
        Note("Select a step or graph node to inspect it here.");
    }
    ImGui::EndChild();
    return true;
}

} // namespace cyxwiz
