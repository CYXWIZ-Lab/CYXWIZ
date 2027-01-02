// Studio Debugger > Overview > Runs and a training run's snapshots (TOFIX178
// 6.3d, approved mockup board Snapshots): Local Debug runs and training runs
// that kept layer snapshots in one list, newest first; picking a training
// run shows its snapshots in Model > Layers and its snapshot table in
// Overview > Compare. The wording comes from training_snapshots_presentation.

#include "studio_debugger_panel.h"
#include "studio_debugger_rolling.h"
#include "../../core/debug_preparation.h"
#include "studio_debugger_difference_inspector.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"

#include "../../core/layer_view_presentation.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../../core/studio_recording.h"
#include "../../core/training_checkpoint.h"
#include "../../core/studio_compare_presentation.h"
#include "../../core/studio_hover.h"
#include "../../core/project_manager.h"

#include <algorithm>
#include <cmath>

namespace cyxwiz {

namespace ts = training_snapshots;

namespace {

// Older recordings kept only the exact revision. Recover a second comparison
// key on the reader thread, from the active project's own verified graph.
void RestoreInputIdentity(StudioRecording& graph, const TrainingRunRecord& record,
                          const std::filesystem::path& root) {
    if (graph.replay_revision || !graph.revision || !root.is_absolute() ||
        graph.project.empty() || graph.project != StudioProjectKey(root)) return;
    const auto& id = record.checkpoint_id.empty() ? record.run_id : record.checkpoint_id;
    if (id.empty() || id == "." || id == ".." || std::filesystem::path(id).filename() != id) return;
    const auto folder = root / "checkpoints" / id;
    for (auto which : {RunCheckpoint::LatestResume, RunCheckpoint::Best}) {
        const auto path = FindRunCheckpoint(folder, which);
        if (path && RestoreStudioReplayRevision(graph, ReadCheckpointGraph(*path, id))) return;
    }
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace

std::string StudioDebuggerPanel::DataItemsNotStarted(const DataItemsStart& start, const std::string& what) {
    if (!start.loading.empty())
        return "loading " + start.loading + " first (its data is not loaded in this session); press Compute when it "
               "is loaded";
    return what + " need the graph's data and a clean compile";
}

const StudioDebuggerSampleFacts& StudioDebuggerPanel::ShownSampleFacts() const {
    return shown_training_run_.empty() ? session_.sample_facts : shown_training_facts_;
}

const std::optional<TrainingRunRecord>& StudioDebuggerPanel::ShownTrainingRecord() const {
    static const std::optional<TrainingRunRecord> none;
    return shown_training_run_.empty() ? none : shown_training_record_;
}

void StudioDebuggerPanel::ShowTrainingRun(const std::string& run_id) {
    ResetReplay();
    section_view_[static_cast<int>(StudioDebuggerSection::Training)] = 0;
    selection_error_.clear();
    shown_training_run_ = run_id;
    if (!rolling_view_) rolling_view_ = std::make_shared<StudioRollingView>();
    rolling_view_->archive.reset();
    rolling_view_->show_archive = true;
    rolling_view_->tab = 0;
    recording_.reset();
    recorded_node_ = -1;
    center_recording_ = true;
    optimizer_.reset();
    differences_.reset();
    device_export_.reset();
    // Model > Layers reads this run from now on (a snapshot opened from
    // Compare before Layers is shown is kept).
    contributions_cache_.reset();
    layer_capture_.reset();
    ++layer_capture_id_;
    layer_capture_run_id_ = run_id;
    layer_capture_label_.clear();
    layer_capture_labels_.clear();
    layer_capture_listed_ = false;
    selected_layer_ = 0;
    shown_training_record_.reset();
    training_preparation_.reset();
    shown_training_captures_.clear();
    shown_training_read_ = false;
    shown_training_facts_ = {};
    struct Loaded {
        std::optional<TrainingRunRecord> record;
        std::shared_ptr<StudioRecording> graph;
        std::shared_ptr<debug_prep::History> preparation;
        std::shared_ptr<rolling::Window> interval;
        std::vector<LayerCaptureInfo> captures;
    };
    auto loaded = std::make_shared<Loaded>();
    AsyncTaskManager::Instance().RunAsync(
        "Studio Debugger: read a training run",
        [loaded, run_id, root = std::filesystem::path(ProjectManager::Instance().GetProjectRoot())](LambdaTask&) {
            loaded->record = LoadTrainingRunRecord(run_id);
            if (loaded->record && !loaded->record->studio_graph.empty()) {
                loaded->graph = std::make_shared<StudioRecording>(StudioRecording::Decode(loaded->record->studio_graph));
                loaded->preparation = debug_prep::Load(run_id, loaded->graph->revision, true);
                if (auto interval = rolling::Load(run_id, *loaded->graph))
                    loaded->interval = std::make_shared<rolling::Window>(std::move(*interval));
                RestoreInputIdentity(*loaded->graph, *loaded->record, root);
            }
            loaded->captures = ListLayerCaptureInfo(run_id);
        },
        nullptr,
        [this, loaded, run_id](bool ok, const std::string&) {
            if (shown_training_run_ != run_id) return;  // another run is shown now
            recording_ = std::move(loaded->graph);
            recording_id_ = run_id;
            shown_training_record_ = loaded->record;
            training_preparation_ = std::move(loaded->preparation);
            if (rolling_view_) rolling_view_->archive = std::move(loaded->interval);
            shown_training_captures_ = loaded->captures;
            shown_training_read_ = true;
            if (!ok || (!loaded->record && loaded->captures.empty())) {
                selection_error_ = "This recording is unavailable. Refresh saved runs and choose another.";
                shown_training_run_.clear();
                return;
            }
            if (const auto& r = loaded->record) {
                shown_training_facts_.item_names = r->item_names;
                shown_training_facts_.class_names = r->class_names;
                shown_training_facts_.output_rule = r->output_rule;
                if (!r->label_values.empty())
                    shown_training_facts_.labels = layer_view::ItemLabels(r->label_values, r->label_shape);
            }
        });
}

const StudioRecording& StudioDebuggerPanel::Recording() const {
    const bool training = !shown_training_run_.empty();
    const auto& id = training ? shown_training_run_ : session_.run_id;
    if (!recording_ || recording_id_ != id) {
        recording_id_ = id;
        recording_ = std::make_shared<StudioRecording>(StudioRecording::Decode(
            training ? (shown_training_record_ ? shown_training_record_->studio_graph : std::string{}) : session_.studio_graph));
    }
    return *recording_;
}

bool StudioDebuggerPanel::CanFocusRecorded(int id) const {
    return shown_training_run_.empty() && current_graph && MatchStudioGraph(Recording(), current_graph(), id).allowed;
}

void StudioDebuggerPanel::ReadCanvasEvidence(int id, int pin, bool input, studio_hover::Evidence& out) const {
    const bool local = shown_training_run_.empty();
    if (!current_graph || (local && !has_session_)) return;
    const auto& run = local ? session_.run_id : shown_training_run_;
    const auto* capture = local && session_.debug_result.layer_capture
        ? session_.debug_result.layer_capture.get()
        : (!layer_capture_loading_ && layer_capture_run_id_ == run ? layer_capture_.get() : nullptr);
    if (run.empty() || (!capture && !local) || !Recording().Find(id)) return;
    if (!MatchStudioGraph(Recording(), current_graph(), id).allowed) return;

    if (local) {
        for (const auto& trace : session_.traces) {
            if (trace.node_id != id) continue;
            // A query result describes the node, never an input pin. Use the
            // recorded dimensions only, without exposing SQL or cell values.
            if (pin < 0 && trace.phase == "SQLQuery" && trace.status == "ok" &&
                trace.input_shape.size() == 2 && trace.output_shape.size() == 2) {
                out.source = "Local Debug";
                out.shape = std::to_string(trace.input_shape[0]) + " in, " +
                            std::to_string(trace.output_shape[0]) + " out · " +
                            std::to_string(trace.output_shape[1]) + " columns";
                return;
            }
            if (trace.phase != "DataSplit") continue;
            const auto& data = trace.payload;
            if (!data.contains("selected_part") || !data["selected_part"].is_string()) continue;
            studio_hover::Partition split;
            size_t i = 0;
            for (const auto* key : {"train_rows", "validation_rows", "test_rows"}) {
                if (!data.contains(key) || !data[key].is_number_unsigned()) return;
                split.rows[i++] = data[key].get<uint64_t>();
            }
            split.selection = data["selected_part"].get<std::string>();
            if (data.contains("message") && data["message"].is_string()) {
                const auto& text = data["message"].get_ref<const std::string&>();
                const auto start = text.find("\nRow ");
                if (start != std::string::npos) split.selection = text.substr(start + 1);
            }
            out.split = std::move(split);
            return;
        }
    }
    if (!capture) return;
    const CapturedLayer* layer = nullptr;
    for (const auto& entry : capture->Layers()) {
        if (entry.node_id != id) continue;
        if (layer) return; // Repeated calls need the debugger's call selector.
        layer = &entry;
    }
    if (!layer) return;
    const auto role = input ? CapturedTensorRole::Input : CapturedTensorRole::Output;
    const CapturedTensor* tensor = nullptr;
    if (pin >= 0 && std::any_of(layer->ports.begin(), layer->ports.end(),
        [input](const auto& p) { return p.output != input && p.pin_id >= 0; })) {
        for (const auto& port : layer->ports) {
            if (port.output == input || port.pin_id != pin) continue;
            if (tensor || !port.unavailable.empty() || port.tensor_name.empty()) return;
            tensor = layer->Find(role, port.tensor_name);
        }
    } else {
        if (pin >= 0 && !out.allow_unmapped) return;
        for (const auto& item : layer->tensors) {
            if (item.role != role) continue;
            if (tensor) return;
            tensor = &item;
        }
    }
    if (!tensor) return;
    out.source = local ? "Local Debug" : "Capture";
    if (!local && layer_capture_label_.starts_with("epoch_")) {
        const auto first = layer_capture_label_.find_first_not_of('0', 6);
        if (first != std::string::npos) out.source += " · epoch " + layer_capture_label_.substr(first);
    }
    switch (tensor->tensor.GetDataType()) {
        case DataType::Float32: out.dtype = "Float32"; break;
        case DataType::Float64: out.dtype = "Float64"; break;
        case DataType::Int32: out.dtype = "Int32"; break;
        case DataType::Int64: out.dtype = "Int64"; break;
        case DataType::UInt8: out.dtype = "UInt8"; break;
        default: break;
    }
    for (auto dim : tensor->tensor.Shape()) {
        if (!out.shape.empty()) out.shape += " × ";
        out.shape += std::to_string(dim);
    }
}

void StudioDebuggerPanel::SelectRecordedGraphNode(int id) {
    recorded_node_ = id;
    center_recording_ = true;
    replay_.playing = false;
    if (shown_training_run_.empty()) {
        SelectGraphNode(id);
        MatchTraceLayer();
        return;
    }
    // A pipeline node can have graph evidence without a model call.
    // Keep that selection even when a snapshot is still loading.
    layer_keep_node_.reset();
    replay_.missing = true;
    if (!layer_capture_) return;
    const auto& layers = layer_capture_->Layers();
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].node_id != id) continue;
        PickLayer(i);
        break;
    }
}

void StudioDebuggerPanel::RenderRecordedGraph(bool replay) {
    const auto& graph = Recording();
    if (graph.nodes.empty()) {
        Wrapped(DebuggerMuted(), "Reference only. No verified graph was saved with this run.");
        return;
    }
    const bool training = !shown_training_run_.empty();
    if (!training && graph.Find(selected_graph_node_) && selected_graph_node_ != recorded_node_) {
        recorded_node_ = selected_graph_node_;
        center_recording_ = true;
    }
    if (!graph.Find(recorded_node_)) recorded_node_ = graph.nodes.front().id;
    const auto match = MatchStudioGraph(graph, current_graph ? current_graph() : StudioRecording{}, recorded_node_);
    Wrapped(match.allowed ? DebuggerSuccess() : DebuggerWarning(),
            (match.allowed ? "Link available    " : "Reference only    ") + match.reason);
    const auto label = [](const RecordedNode& n) { return n.name + " #" + std::to_string(n.id); };
    const auto describe = [&](const RecordedEdge& e) {
        const auto* a = graph.Find(e[0]);
        const auto* b = graph.Find(e[2]);
        return (a ? label(*a) : "#" + std::to_string(e[0])) + " pin " + std::to_string(e[1]) + " -> " +
               (b ? label(*b) : "#" + std::to_string(e[2])) + " pin " + std::to_string(e[3]);
    };
    if (!match.changed.empty()) {
        const auto& edge = match.changed.front();
        Wrapped(DebuggerWarning(), "Changed connection  |  " + describe(edge));
        if (graph.Find(edge[2]) && ui::LinkButton("Inspect changed input")) SelectRecordedGraphNode(edge[2]);
    }
    ImGui::SetNextItemWidth(std::min(225.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##recordedNode", label(*graph.Find(recorded_node_)).c_str())) {
        for (const auto& node : graph.nodes)
            if (ImGui::Selectable(label(node).c_str(), node.id == recorded_node_)) SelectRecordedGraphNode(node.id);
        ImGui::EndCombo();
    }
    SameLineIfFits(134.f);
    const auto prior_scale = recording_scale_;
    if (ui::SecondaryButton("-##recording")) recording_scale_ = std::max(.25f, recording_scale_ / 1.25f);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom out of the frozen graph");
    ImGui::SameLine();
    if (ui::SecondaryButton("+##recording")) recording_scale_ = std::min(2.f, recording_scale_ * 1.25f);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom in on the frozen graph");
    float min_x = graph.nodes.front().x, min_y = graph.nodes.front().y, max_x = min_x;
    for (const auto& n : graph.nodes) {
        min_x = std::min(min_x, n.x);
        min_y = std::min(min_y, n.y);
        max_x = std::max(max_x, n.x);
    }
    const bool linear = max_x == min_x;
    const float extent = linear ? 150.f * graph.nodes.size() : (max_x - min_x) * .65f + 135.f;
    SameLineIfFits(65.f);
    if (ui::SecondaryButton("Fit##recording")) {
        recording_scale_ = std::clamp((ImGui::GetWindowWidth() - 52.f) / extent, .25f, 1.5f);
        center_recording_ = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit the recorded architecture to this panel");
    if (prior_scale != recording_scale_) center_recording_ = true;
    ImGui::BeginChild("##recordedGraph", ImVec2(0, replay ? 190.f : 144.f), false, ImGuiWindowFlags_HorizontalScrollbar);
    const auto origin = ImGui::GetCursorScreenPos();
    const float z = recording_scale_, w = 126.f*z, h = 48.f*z;
    std::map<int, ImVec2> points;
    float right = 0, bottom = 0;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        const float x = 6.f + (linear ? 150.f * i : (node.x - min_x) * .65f) * z;
        const float y = 8.f + (linear ? 0.f : (node.y - min_y) * .65f * z);
        points[node.id] = ImVec2(origin.x + x, origin.y + y);
        right = std::max(right, x + w);
        bottom = std::max(bottom, y + h);
    }
    auto* draw = ImGui::GetWindowDrawList();
    for (const auto& edge : graph.edges) {
        if (!points.count(edge[0]) || !points.count(edge[2])) continue;
        const auto a = points.at(edge[0]), b = points.at(edge[2]);
        const bool changed = std::find(match.changed.begin(), match.changed.end(), edge) != match.changed.end();
        const bool selected = edge[0] == recorded_node_ || edge[2] == recorded_node_;
        const auto color = DebuggerU32(changed ? DebuggerWarning() : selected ? DebuggerSuccess() : DebuggerMuted());
        const float thickness = changed ? 3.f : 1.6f;
        if (b.x - a.x > 2.f*w && std::abs(a.y-b.y) < h) {
            // Keep skip connections clear of intermediate node labels.
            const float lane = std::max(a.y,b.y) + h + 35.f*z;
            draw->AddBezierCubic({a.x+w,a.y+h*.65f},{a.x+w+18*z,lane},{b.x-18*z,lane},{b.x,b.y+h*.65f},
                                  color, thickness);
            bottom = std::max(bottom, lane - origin.y);
        } else {
            draw->AddBezierCubic({a.x+w,a.y+h*.5f},{a.x+w+18*z,a.y+h*.5f},{b.x-18*z,b.y+h*.5f},
                                  {b.x,b.y+h*.5f}, color, thickness);
        }
    }
    for (const auto& n : graph.nodes) {
        const ImVec2 p = points.at(n.id), end(p.x+w, p.y+h);
        ImGui::SetCursorScreenPos(p);
        ImGui::PushID(n.id);
        if (ImGui::InvisibleButton("##recorded", {w,h})) SelectRecordedGraphNode(n.id);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s  |  Inspect recorded pins", label(n).c_str());
        draw->AddRectFilled(p, end, DebuggerU32(DebuggerPanelBg()), 5.f);
        const bool selected = n.id == recorded_node_;
        if (selected) draw->AddRectFilled(p, end, DebuggerU32(DebuggerAccentText(), .34f), 5.f);
        draw->AddRect(p, end, DebuggerU32(selected ? DebuggerAccentText() : DebuggerMuted(), selected ? 1.f : .42f), 5.f);
        draw->PushClipRect(p, end, true);
        const float font = ImGui::GetFontSize();
        const auto number = "#" + std::to_string(n.id);
        if (z >= .72f) {
            const float size = font * std::min(1.f,z);
            const float width = ImGui::CalcTextSize(n.name.c_str()).x;
            std::string text = n.name;
            if (width * size / font > w-12*z) {
                const char* rest = nullptr;
                ImGui::GetFont()->CalcTextSizeA(size, w-12*z-ImGui::CalcTextSize("...").x, 0.f,
                                                text.c_str(), nullptr, &rest);
                if (rest) text = text.substr(0, rest-text.c_str()) + "...";
            }
            draw->AddText(ImGui::GetFont(), size, {p.x+6*z,p.y+4*z}, DebuggerU32(DebuggerBright()), text.c_str());
            draw->AddText(ImGui::GetFont(), size, {p.x+6*z,p.y+24*z}, DebuggerU32(DebuggerText()), number.c_str());
        } else {
            const float size = std::min(h-1.f, font);
            draw->AddText(ImGui::GetFont(), size, {p.x+3.f,p.y+(h-size)*.5f}, DebuggerU32(DebuggerBright()), number.c_str());
        }
        draw->PopClipRect();
        ImGui::PopID();
    }
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy({right+5.f,bottom+5.f});
    if (center_recording_) {
        const auto p = points.at(recorded_node_);
        ImGui::SetScrollFromPosX(p.x-ImGui::GetWindowPos().x + w*.5f, .5f);
        ImGui::SetScrollFromPosY(p.y-ImGui::GetWindowPos().y + h*.5f, .5f);
        center_recording_ = false;
    }
    ImGui::EndChild();
    const auto touches = [&](const auto& e) { return e[0] == recorded_node_ || e[2] == recorded_node_; };
    if (match.route_checked) {
        const bool changed = std::any_of(match.changed.begin(), match.changed.end(), touches);
        Wrapped(changed ? DebuggerWarning() : DebuggerMuted(), changed ? "Selected route changed" : "Selected route unchanged");
    }
    for (const auto& edge : graph.edges) if (touches(edge)) Wrapped(DebuggerText(), describe(edge));
    if (ui::SecondaryButton("Focus in Studio", match.allowed && !!focus_node_callback_, match.reason.c_str()) &&
        current_graph && MatchStudioGraph(graph, current_graph(), recorded_node_).allowed)
        focus_node_callback_(recorded_node_);
    if (!replay) {
        SameLineIfFits(150.f);
        if (ui::GhostButton("Inspect recording")) {
            SelectSection(StudioDebuggerSection::Replay);
            replay_.reference = true;
            SelectRecordedGraphNode(recorded_node_);
        }
    }
}

void StudioDebuggerPanel::BrowseRuns() {
    if (RecordingBusy()) return;
    selection_error_.clear();
    SelectSection(StudioDebuggerSection::Overview);
    section_view_[0] = 1;
    EnsureHistory();
}

void StudioDebuggerPanel::InspectRun(const ts::RunRow& row) {
    if (RecordingBusy() || history_refresh_in_progress_ || !studio_compare::InScope(row.project, RunScope())) return;
    selection_error_.clear();
    if (row.training) ShowTrainingRun(row.run_id);
    else LoadStoredRun(row.run_id);
}

void StudioDebuggerPanel::RenderCompareStart() {
    using namespace studio_compare;
    const auto scope = RunScope();
    const auto start = Describe(RecordingBusy(), history_refresh_in_progress_, history_loaded_,
        history_failed_, history_scope_ == scope, scope.empty(), !training_run_rows_.empty(),
        !session_.run_history.empty(), LatestRun() != nullptr);
    ImGui::BeginChild("##compareStart");
    if (BeginCard("##start")) {
        Wrapped(DebuggerBright(), start.heading);
        Wrapped(DebuggerMuted(), start.hint);
        if (start.state == State::Failed) {
            if (ui::SecondaryButton("Retry")) RequestRunHistoryRefresh();
            if (!history_error_.empty() && ImGui::TreeNode("Details")) {
                Wrapped(DebuggerMuted(), history_error_);
                ImGui::TreePop();
            }
        } else if (start.state == State::Ready || start.state == State::Empty) {
            const bool ready = start.state == State::Ready;
            const auto& rows = recent_runs_;
            ImGui::Spacing();
            if (ready) {
                if (ui::PrimaryButton("Open saved runs")) BrowseRuns();
                SameLineIfFits(145.f);
            }
            if (ready ? ui::SecondaryButton("Layer capture") : ui::PrimaryButton("Set up layer capture"))
                open_capture_requested_ = true;
            ImGui::SetItemTooltip("Choose what to keep during Local Debug and training.");
            if (!ready && !scope.empty()) {
                SameLineIfFits(175.f);
                if (ui::SecondaryButton("Browse all projects")) {
                    all_projects_ = true;
                    BrowseRuns();
                }
            }
            ImGui::Spacing();
            if (!rows.empty()) {
                const auto& latest = rows.front();
                Wrapped(DebuggerBright(), scope.empty() ? "Recent across all projects" : "Recent in this project");
                Wrapped(DebuggerText(), latest.kind + "    " + latest.when);
                Wrapped(DebuggerMuted(), Origin(latest.project, StudioProjectKey(ProjectManager::Instance().GetProjectRoot())));
                Wrapped(DebuggerMuted(), latest.detail);
                if (ui::SecondaryButton("Inspect latest")) InspectRun(latest);
                ImGui::SetItemTooltip("Inspect %s in Compare", latest.run_id.c_str());
            } else {
                Wrapped(DebuggerBright(), "Recording a training run");
                Wrapped(DebuggerMuted(), "Select Training, every N epochs in Layer capture, then start training with F5. Enable Record backward history before training to inspect individual pins.");
            }
            ImGui::Spacing();
            if (ImGui::TreeNode("What can I compare?")) {
                Wrapped(DebuggerText(), "Training   Inspect snapshots or backward pins from one run. Select another recording to compare outputs or parameter gradients.");
                Wrapped(DebuggerText(), "Local Debug   Compare a saved run with the current session in memory.");
                ImGui::TreePop();
            }
        }
    }
    EndCard();
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderRunInspector() {
    const bool training = !shown_training_run_.empty();
    if (load_in_progress_ || (training && !shown_training_read_)) {
        Wrapped(DebuggerMuted(), "Opening recording...");
        return;
    }
    if (!training && !has_session_) {
        Wrapped(DebuggerMuted(), "Nothing selected");
        return;
    }
    const auto& id = training ? shown_training_run_ : session_.run_id;
    Wrapped(DebuggerBright(), training ? "Training history" :
        std::string(id == current_run_id_ ? "Current " : "Saved ") + DebuggerRunScope(session_));
    Wrapped(DebuggerMuted(), studio_compare::Origin(Recording().project, StudioProjectKey(ProjectManager::Instance().GetProjectRoot())));
    const auto when = ts::WhenFromRunId(id);
    if (!when.empty()) Wrapped(DebuggerText(), when);
    if (training) {
        Wrapped(DebuggerText(), std::to_string(shown_training_captures_.size()) + " snapshots");
    } else {
        Wrapped(DebuggerText(), std::to_string(session_.traces.size()) + " traces    " +
                               std::to_string(session_.issues.size()) + " issues");
    }
    Wrapped(DebuggerMuted(), id);
    ImGui::Spacing();
    if (training && section_view_[0] == 2 && snapshot_view_ == 1 && differences_ && !RecordingBusy())
        RenderDifferenceInspector(*differences_);
    if (training && section_view_[0] == 2 && snapshot_view_ == 2)
        RenderDeviceExport(true);
}

void StudioDebuggerPanel::RenderRunHistory() {
    const auto project = StudioProjectKey(ProjectManager::Instance().GetProjectRoot());
    const auto& rows = recent_runs_;
    const bool busy = RecordingBusy();

    ImGui::BeginChild("StudioDebuggerRunHistory", ImVec2(0.0f, 0.0f), false);
    ImGui::BeginDisabled(busy);
    if (ui::GhostButton("This project", !project.empty(), "Open a project to narrow the list", !all_projects_ && !project.empty())) {
        all_projects_ = false;
        EnsureHistory();
    }
    SameLineIfFits(125.f);
    if (ui::GhostButton("All projects", true, nullptr, all_projects_ || project.empty())) {
        all_projects_ = true;
        EnsureHistory();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Include earlier recordings with unknown project identity");
    if (!history_failed_) {
        SameLineIfFits(95.f);
        if (ui::GhostButton("Refresh", !history_refresh_in_progress_, "Reading saved runs"))
            RequestRunHistoryRefresh();
        ImGui::SetItemTooltip("Check the recording folder again, including runs saved by another window.");
    }
    ImGui::EndDisabled();
    if (busy || history_failed_) {
        Wrapped(DebuggerMuted(), busy ? "Wait for the active run or load to finish." : "Could not read saved runs.");
        if (!busy && ui::SecondaryButton("Retry")) RequestRunHistoryRefresh();
        ImGui::EndChild();
        return;
    }
    Wrapped(DebuggerMuted(), "Newest recordings first. Choose Compare to inspect a saved run.");
    if (!shown_training_run_.empty() || has_session_) RenderRecordedGraph(false);
    if (history_refresh_in_progress_ || !history_loaded_ || history_scope_ != RunScope()) {
        ImGui::TextDisabled("Reading saved runs...");
        ImGui::EndChild();
        return;
    }
    ImGui::Spacing();
    if (rows.empty()) {
        Wrapped(DebuggerMuted(), RunScope().empty() ? "No saved recordings." : "No recordings in this project. Choose All projects to include older runs.");
        if (ui::SecondaryButton("Set up layer capture")) open_capture_requested_ = true;
        ImGui::EndChild();
        return;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    for (const auto& row : rows) {
        ImGui::PushID(row.run_id.c_str());
        const bool shown = row.training ? row.run_id == shown_training_run_
                                        : shown_training_run_.empty() && row.run_id == session_.run_id;
        ImGui::PushStyleColor(ImGuiCol_ChildBg, shown ? t.bg_raised : DebuggerPanelBg());
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 8.0f));
        ImGui::BeginChild("run", ImVec2(0.0f, 0.0f), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);

        // Kind badge, title and time on one line (wrapping when narrow).
        const ImVec2 badge = ImGui::CalcTextSize(row.kind.c_str());
        const ImVec2 pad(8.0f, 2.0f);
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(badge.x + pad.x * 2, badge.y + pad.y * 2));
        ImVec4 fill = row.training ? t.accent : t.bg_window;
        if (row.training) fill.w = 0.35f;
        ImGui::GetWindowDrawList()->AddRectFilled(at, ImVec2(at.x + badge.x + pad.x * 2, at.y + badge.y + pad.y * 2),
                                                  ui::ToU32(fill), 9.0f);
        ImGui::GetWindowDrawList()->AddText(ImVec2(at.x + pad.x, at.y + pad.y),
                                            ui::ToU32(row.training ? t.text_bright : t.text_dim), row.kind.c_str());
        const bool current = !row.training && row.run_id == current_run_id_;
        const std::string title = row.title + (current ? "  (latest)" : "");
        SameLineIfFits(ImGui::CalcTextSize(title.c_str()).x, 10.0f);
        Wrapped(DebuggerBright(), title);
        if (!row.when.empty()) {
            SameLineIfFits(ImGui::CalcTextSize(row.when.c_str()).x, 10.0f);
            ImGui::TextColored(DebuggerMuted(), "%s", row.when.c_str());
        }
        Wrapped(DebuggerMuted(), studio_compare::Origin(row.project, project));
        Wrapped(DebuggerText(), row.detail);

        // A Local Debug run's other facts, under Details.
        bool details_clicked = false;
        if (!row.details.empty()) {
            const bool open = open_run_details_.count(row.run_id) > 0;
            if (ui::LinkButton(open ? "Hide" : "Details")) {
                details_clicked = true;
                if (open)
                    open_run_details_.erase(row.run_id);
                else
                    open_run_details_.insert(row.run_id);
            }
            if (open && ImGui::BeginTable("##details", 4, ImGuiTableFlags_SizingStretchProp)) {
                for (size_t i = 0; i < row.details.size(); ++i) {
                    if (i % 2 == 0) ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextColored(DebuggerMuted(), "%s", row.details[i].first.c_str());
                    ImGui::TableNextColumn();
                    Wrapped(DebuggerText(), row.details[i].second);
                }
                ImGui::EndTable();
            }
        }
        const bool open = ui::SecondaryButton(shown ? "Selected" : "Open", !shown && !load_in_progress_ && !run_in_progress_);
        SameLineIfFits(118.f);
        const bool compare = ui::GhostButton("Compare", !load_in_progress_ && !run_in_progress_);
        const bool clicked = !details_clicked && ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) &&
                             ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !ImGui::IsAnyItemActive() &&
                             !ImGui::IsAnyItemHovered();
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if ((clicked || open || compare) && !shown && !load_in_progress_ && !run_in_progress_) {
            InspectRun(row);
        }
        if (compare) section_view_[0] = 2;
        if (open && row.training) {
            SelectSection(StudioDebuggerSection::Replay);
            section_view_[static_cast<int>(active_section_)] = 0;
        }
        ImGui::Spacing();
        ImGui::PopID();
    }
    Wrapped(DebuggerFaint(), "Click a run to show it; Compare and Model \xE2\x80\xBA Layers follow the shown run.");
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderSnapshotTable() {
    static const char* const views[] = {"Snapshots", "Numerical differences", "Device & export"};
    SubViewSelector("##training_compare", views, 3, &snapshot_view_);
    if (snapshot_view_ == 2) {
        RenderDeviceExport(false);
        return;
    }
    if (snapshot_view_ == 1) {
        RenderNumericalDifferences();
        return;
    }
    const auto table = ts::SnapshotTableFor(shown_training_run_, shown_training_record_, shown_training_captures_);
    ImGui::BeginChild("StudioDebuggerSnapshots", ImVec2(0.0f, 0.0f), false);
    Wrapped(DebuggerBright(), table.heading);
    ImGui::Spacing();
    if (table.rows.empty()) {
        Wrapped(DebuggerMuted(), shown_training_read_ ? "This run has no snapshots left in the run store."
                                                      : "Reading the run's snapshots...");
        ImGui::EndChild();
        return;
    }
    const auto open = [this](const std::string& label) {
        ShowLayerSnapshot(label);
        active_section_ = StudioDebuggerSection::Model;
        section_view_[static_cast<int>(StudioDebuggerSection::Model)] = 0;
    };
    if (ImGui::GetContentRegionAvail().x < 44.f * ImGui::GetFontSize()) {
        for (const auto& row : table.rows) {
            ImGui::PushID(row.label.c_str());
            if (BeginCard("##epoch")) {
                Wrapped(DebuggerBright(), "Epoch " + std::to_string(row.epoch) + "    " + row.size);
                Wrapped(DebuggerText(), table.metric_header + "    " + row.val_metric);
                Wrapped(DebuggerMuted(), "Training loss    " + row.train_loss + "    Validation loss    " + row.val_loss);
                if (ui::LinkButton("Open in Model > Layers")) open(row.label);
            }
            EndCard();
            ImGui::PopID();
        }
    } else if (ImGui::BeginTable("##snapshots", 6, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_PadOuterX)) {
        ImGui::TableSetupColumn("Epoch");
        ImGui::TableSetupColumn("Training loss");
        ImGui::TableSetupColumn("Validation loss");
        ImGui::TableSetupColumn(table.metric_header.c_str());
        ImGui::TableSetupColumn("Size");
        ImGui::TableSetupColumn("");
        ImGui::TableHeadersRow();
        for (const auto& row : table.rows) {
            ImGui::PushID(row.label.c_str());
            ImGui::TableNextRow();
            // Text cells at the link's height, so every row lines up.
            const auto cell = [](const std::string& text) {
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(text.c_str());
            };
            cell(std::to_string(row.epoch));
            cell(row.train_loss);
            cell(row.val_loss);
            cell(row.val_metric);
            cell(row.size);
            ImGui::TableNextColumn();
            if (ui::LinkButton("Open in Model \xE2\x80\xBA Layers")) {
                open(row.label);
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::Spacing();
    Wrapped(DebuggerMuted(), table.note);
    ImGui::EndChild();
}

}  // namespace cyxwiz
