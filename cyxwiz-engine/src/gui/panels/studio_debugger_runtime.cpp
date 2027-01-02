#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "studio_tensor_page.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/tensor_watch.h"
#include "../../core/live_graph_compile.h"
#include "../../core/training_manager.h"
#include "../ui_widgets.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <climits>

namespace cyxwiz {
namespace {
using Event = TrainingTraceEvent;
using Events = std::vector<const Event*>;

void Field(const char* title, const std::string& value) {
    ImGui::TextColored(DebuggerMuted(), "%s", title);
    SameLineIfFits(116.f);
    ImGui::TextWrapped("%s", value.empty() ? "Unavailable" : value.c_str());
}

void Timing(const char* name, float ms, const char* tip) {
    ImGui::TextColored(DebuggerMuted(), "%s", name);
    SameLineIfFits(105.f);
    if (ms >= 0)
        ImGui::Text("%.4f ms", ms);
    else
        ImGui::TextDisabled("Unmeasured");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("%s", tip);
}

std::string Position(const Event& e) {
    if (e.epoch <= 0) return "Run event";
    auto text = "Epoch " + std::to_string(e.epoch);
    if (e.batch > 0) text += "    Batch " + std::to_string(e.batch);
    return text;
}

bool MatchesScope(const Event& e, int scope) {
    switch (scope) {
        case 1: return e.stage == "ValidationCompleted" || e.stage == "ValidationSkipped";
        case 2: return e.metric_scope == "checkpoint" || e.stage == "CheckpointRestored" ||
                       e.stage.starts_with("ResumeCheckpoint.");
        case 3: return e.training_task;
        case 4: return e.stage == "CheckpointRestored" || e.stage == "HeldOutTestCompleted";
        case 5: return e.metric_scope == "background";
        case 6: return e.metric_scope == "batch" || e.metric_scope == "train" ||
                       e.stage == "TrainingTerminal" || e.stage == "EarlyStopped";
        default: return true;
    }
}

Events Requests(const TrainingTraceSummary& trace) {
    Events result;
    if (!trace.loader_events.empty()) {
        for (const auto& e : trace.loader_events)
            result.push_back(&e);
    } else {
        for (const auto& e : trace.recent_events)
            if (e.stage == "GetNextBatch")
                result.push_back(&e);
    }
    return result;
}

// Add only the selected request when it has aged out of the general window.
// A retained request and the original event share the same sequence number.
Events Window(const TrainingTraceSummary& trace, const std::string& key) {
    Events result;
    for (const auto& e : trace.recent_events)
        result.push_back(&e);
    for (const auto& e : trace.loader_events) {
        if (trace.run_id + "/" + std::to_string(e.sequence) == key &&
            (result.empty() || e.sequence < result.front()->sequence)) {
            result.insert(result.begin(), &e);
            break;
        }
    }
    return result;
}

int Navigate(int index, int count) {
    if (ui::SecondaryButton("Previous", index > 0, "Select the preceding visible record"))
        --index;
    SameLineIfFits(72.f);
    if (ui::SecondaryButton("Next", index + 1 < count, "Select the next visible record"))
        ++index;
    SameLineIfFits(110.f);
    if (ui::SecondaryButton("Latest", count > 0, "Return to the newest retained record"))
        index = count - 1;
    SameLineIfFits(75.f);
    ImGui::TextDisabled("%d / %d", index + 1, count);
    return index;
}
} // namespace

std::string StudioDebuggerPanel::EventKey(const TrainingTraceEvent& e) const {
    const auto& trace = session_.training_trace;
    if (e.sequence)
        return trace.run_id + "/" + std::to_string(e.sequence);
    // Older frozen traces only have a stable ordinal within their recording.
    return trace.run_id + "/saved/" + std::to_string(&e - trace.recent_events.data());
}

std::vector<const TrainingTraceEvent*> StudioDebuggerPanel::VisibleEvents() const {
    auto rows = Window(session_.training_trace, selected_runtime_event_key_);
    std::erase_if(rows, [&](const auto* e) {
        return !MatchesScope(*e, event_scope_) || (timed_only_ && e->duration_ms <= 0) || (event_batch_ && e->batch != event_batch_) ||
               (!ContainsIgnoreCase(e->stage, event_filter_) && !ContainsIgnoreCase(e->thread_id, event_filter_) &&
                !ContainsIgnoreCase(e->message, event_filter_) && !ContainsIgnoreCase(e->status, event_filter_));
    });
    return rows;
}

void StudioDebuggerPanel::RenderEventPicker() {
    ImGui::SetNextItemWidth(std::min(220.f, ImGui::GetContentRegionAvail().x));
    bool changed =
        ImGui::InputTextWithHint("##filter", "Stage, thread or message", event_filter_, sizeof(event_filter_));
    SameLineIfFits(166.f);
    ImGui::SetNextItemWidth(std::min(158.f, ImGui::GetContentRegionAvail().x));
    changed |= ImGui::Combo("##scope", &event_scope_,
                            "All events\0Validation\0Checkpoints\0Training tasks\0Model and test\0Background\0Training\0");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Filter recorded events by their role in this run");
    SameLineIfFits(105.f);
    changed |= ImGui::Checkbox("Timed only", &timed_only_);
    SameLineIfFits(138.f);
    ImGui::SetNextItemWidth(90);
    changed |= ImGui::InputInt("Batch", &event_batch_);
    event_batch_ = std::max(0, event_batch_);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Enter 0 to include all batches");
    SameLineIfFits(73.f);
    if (ui::GhostButton("Clear")) {
        event_scope_ = 0;
        event_filter_[0] = 0;
        event_batch_ = 0;
        timed_only_ = false;
        changed = true;
    }
    if (changed)
        timeline_zoom_.reset();
    const auto rows = VisibleEvents();
    int selected = -1;
    for (int i = 0; i < int(rows.size()); ++i)
        if (EventKey(*rows[i]) == selected_runtime_event_key_)
            selected = i;
    const int next = Navigate(selected, int(rows.size()));
    if (next != selected) {
        selected_runtime_event_key_ = EventKey(*rows[next]);
        timeline_zoom_.reset();
    }
    if (rows.empty())
        ImGui::TextDisabled("No events match these filters.");
    else if (next < 0 && !selected_runtime_event_key_.empty())
        ImGui::TextWrapped("Selection filtered out or expired. Choose Next or Latest.");
}

void StudioDebuggerPanel::RenderEventList() {
    const auto rows = VisibleEvents();
    if (rows.empty())
        return;
    const bool memory = section_view_[static_cast<int>(active_section_)] == 5;
    const bool wide = ImGui::GetContentRegionAvail().x >= 560.f;
    if (!ImGui::BeginTable("##runtimeEvents", wide ? 5 : 3,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable, {0, 184}))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    if (wide)
        ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthFixed, 65);
    ImGui::TableSetupColumn("Stage");
    ImGui::TableSetupColumn("Batch", ImGuiTableColumnFlags_WidthFixed, 56);
    ImGui::TableSetupColumn(memory ? "Held (B)" : "Host (ms)", ImGuiTableColumnFlags_WidthFixed, 90);
    if (wide)
        ImGui::TableSetupColumn(memory ? "Locked (B)" : "End (ms)", ImGuiTableColumnFlags_WidthFixed, 102);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(int(rows.size()));
    const auto anchor = ImGui::GetID("##focusedEvent");
    const auto selected = static_cast<int>(ImGui::GetID(selected_runtime_event_key_.c_str()));
    auto* state = ImGui::GetStateStorage();
    int reveal = -1;
    if (!selected_runtime_event_key_.empty() && state->GetInt(anchor) != selected) {
        for (int i = 0; i < int(rows.size()); ++i) {
            if (EventKey(*rows[i]) != selected_runtime_event_key_) continue;
            reveal = i;
            clipper.IncludeItemByIndex(i);
            state->SetInt(anchor, selected);
            break;
        }
    }
    while (clipper.Step())
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const auto& e = *rows[i];
            const auto key = EventKey(e);
            ImGui::TableNextRow();
            ImGui::PushID(key.c_str());
            if (wide) {
                ImGui::TableNextColumn();
                ImGui::Text(
                    "%llu",
                    static_cast<unsigned long long>(
                        e.sequence ? e.sequence : size_t(&e - session_.training_trace.recent_events.data()) + 1));
            }
            ImGui::TableNextColumn();
            if (ImGui::Selectable(e.stage.c_str(), key == selected_runtime_event_key_,
                                  ImGuiSelectableFlags_SpanAllColumns))
                selected_runtime_event_key_ = key;
            if (i == reveal) ImGui::SetScrollHereY(.5f);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s   %s\n%s", e.stage.c_str(), Position(e).c_str(), e.message.c_str());
            ImGui::TableNextColumn();
            if (e.batch > 0) ImGui::Text("%d", e.batch);
            else ImGui::TextDisabled("-");
            ImGui::TableNextColumn();
            if (memory)
                ImGui::Text("%llu", static_cast<unsigned long long>(e.af_allocated_bytes));
            else if (e.duration_ms > 0)
                ImGui::Text("%.4f", e.duration_ms);
            else
                ImGui::TextDisabled("-");
            if (wide) {
                ImGui::TableNextColumn();
                if (memory)
                    ImGui::Text("%llu", static_cast<unsigned long long>(e.af_locked_bytes));
                else if (e.run_ms >= 0)
                    ImGui::Text("%.4f", double(e.run_ms));
                else
                    ImGui::TextDisabled("Unknown");
            }
            ImGui::PopID();
        }
    ImGui::EndTable();
}

void StudioDebuggerPanel::RenderLoader() {
    const auto& trace = session_.training_trace;
    ImGui::BeginChild("##loader");
    ImGui::TextColored(DebuggerBright(), ICON_FA_CLOCK "  Data Loader");
    Field("Training run", trace.run_id);
    const auto rows = Requests(trace);
    if (rows.empty()) {
        ImGui::TextWrapped("No batch requests retained. Start local training to record loader activity.");
        ImGui::EndChild();
        return;
    }
    int selected = loader_key_.empty() ? int(rows.size()) - 1 : -1;
    for (int i = 0; i < int(rows.size()); ++i)
        if (EventKey(*rows[i]) == loader_key_)
            selected = i;
    ImGui::TextDisabled("Consumer fetch time   /   sampled requests");
    const float width = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const auto p = ImGui::GetCursorScreenPos();
    const float dx = width / rows.size();
    float peak = 0.001f;
    for (auto* e : rows)
        peak = std::max(peak, e->duration_ms);
    ImGui::InvisibleButton("##fetchPlot", {width, 76.f});
    if (ImGui::IsItemHovered()) {
        const int i = std::clamp(int((ImGui::GetMousePos().x - p.x) / dx), 0, int(rows.size()) - 1);
        ImGui::SetTooltip("%s\nFetch %.4f ms", Position(*rows[i]).c_str(), rows[i]->duration_ms);
        if (ImGui::IsItemClicked()) {
            selected = i;
            loader_key_ = EventKey(*rows[i]);
        }
    }
    auto* draw = ImGui::GetWindowDrawList();
    for (int i = 0; i < int(rows.size()); ++i) {
        const float h = std::max(3.f, 72.f * rows[i]->duration_ms / peak);
        draw->AddRectFilled(
            {p.x + dx * i, p.y + 74 - h}, {p.x + dx * (i + 1) - std::min(dx * .15f, 3.f), p.y + 74},
            DebuggerU32(i == selected ? DebuggerAccentText() : DebuggerInfo(), i == selected ? 1.f : .5f), 2.f);
    }
    int next = Navigate(selected, int(rows.size()));
    if (selected != next)
        loader_key_ = next == int(rows.size()) - 1 ? "" : EventKey(*rows[next]);
    if (next < 0) {
        ImGui::TextWrapped("Request expired. Choose another request.");
        ImGui::EndChild();
        return;
    }
    const auto& e = *rows[next];
    ImGui::Separator();
    ImGui::TextColored(DebuggerBright(), "%s", Position(e).c_str());
    SameLineIfFits(160.f);
    if (ui::SecondaryButton("Open in Timeline", true, "Clear filters and select this exact batch request")) {
        selected_runtime_event_key_ = EventKey(e);
        event_scope_ = 0;
        event_batch_ = 0;
        event_filter_[0] = 0;
        timed_only_ = false;
        timeline_zoom_.reset();
        section_view_[static_cast<int>(active_section_)] = 1;
    }
    Timing("Consumer fetch", e.duration_ms, "Elapsed host time in the training fetch, including any wait");
    if (!e.loader)
        ImGui::TextWrapped("This recording has no worker or queue measurements.");
    else {
        const auto& v = *e.loader;
        if (v.node >= 0) {
            ImGui::TextDisabled("Data Loader  #%d", v.node);
            if (focus_node_callback_) {
                const bool match = live_ && current_graph && !trace.run_id.empty() &&
                                   live_->Read().run == trace.run_id &&
                                   MatchStudioGraph(live_->Marker().graph, current_graph(), v.node).allowed;
                SameLineIfFits(124.f);
                if (ui::SecondaryButton("Focus loader", match,
                                        "Requires this training run and the same project and graph"))
                    focus_node_callback_(v.node);
            }
        }
        ImGui::Separator();
        ImGui::TextColored(DebuggerBright(), "CPU conversion");
        Field("Requested", std::to_string(v.requested));
        if (v.helpers < 0)
            ImGui::TextWrapped("This batch path did not report numeric column conversion.");
        else {
            Field("Source", std::string(v.parquet ? "Parquet" : "Arrow") + "    " + std::to_string(v.columns) +
                                " feature columns");
            Field("Allowed", std::to_string(v.allowed));
            Field("Helpers launched", std::to_string(v.helpers));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Largest helper group launched for a single column gather");
            Field("Conversion", v.resident  ? (v.prepared ? "Resident setup" : "Resident reuse")
                                : v.helpers ? "Parallel columns"
                                            : "Inline");
            if (v.conversion_ms >= 0)
                Timing("Column gather", v.conversion_ms, "CPU wall time across the gathers for this request");
        }
        ImGui::Separator();
        ImGui::TextColored(DebuggerBright(), "Prefetch");
        Field("Requested depth", std::to_string(v.prefetch));
        if (v.capacity > 0) {
            const auto label = std::to_string(v.ready) + " of " + std::to_string(v.capacity) + " ready";
            ImGui::ProgressBar(float(v.ready) / v.capacity, {-1, 0}, label.c_str());
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Batches in the queue before this request waited or popped");
            Timing("Consumer wait", v.wait_ms, "Time waiting for a batch when the queue was empty");
            Timing("Producer preparation", v.producer_ms,
                   "Time spent fetching this batch on the background thread");
            ImGui::TextWrapped("One background producer. Preparation can overlap consumer wait.");
        } else
            ImGui::TextWrapped(v.prefetch > 0 ? "No prefetch queue observed for this request."
                                              : "Off. The consumer fetches directly.");
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderEvidenceInspector() {
    inspector_pending_ = false;
    if (active_section_ == StudioDebuggerSection::Diagnostics) {
        ImGui::TextColored(DebuggerBright(), "Diagnostic details");
        if (diagnostic_title_.empty()) {
            ImGui::TextWrapped("Select an error code or Studio event.");
            return;
        }
        ImGui::TextWrapped("%s", diagnostic_title_.c_str());
        ImGui::Separator();
        ImGui::TextWrapped("%s", diagnostic_body_.c_str());
        ImGui::Spacing();
        ImGui::TextWrapped("%s", diagnostic_source_.c_str());
        if (diagnostic_node_ >= 0 && focus_node_callback_ &&
            ui::SecondaryButton("Focus node", CanFocusRecorded(diagnostic_node_),
                                "Requires the same project and graph"))
            focus_node_callback_(diagnostic_node_);
        return;
    }
    const int view = section_view_[static_cast<int>(active_section_)];
    const auto& trace = session_.training_trace;
    if (view == 9) {
        if (show_health_) {
            RenderHealthInspector();
            return;
        }
        ImGui::TextColored(DebuggerBright(), "Tensor watch");
        Field("Capture", layer_capture_run_id_);
        Field("Snapshot", layer_capture_label_);
        const auto it = watch_sets_.find(layer_capture_run_id_);
        if (it != watch_sets_.end() && it->second.capture == layer_capture_id_ && layer_capture_) {
            Field("Pinned", std::to_string(it->second.pins.size()));
            Field("Last scan", it->second.result);
        }
        ImGui::TextWrapped("Each rule applies to one captured output. The first enabled match follows capture order. "
                           "Missing calls stay unknown. Use Breakpoints to pause a new local run.");
        ImGui::TextWrapped("A saved evaluation slot does not identify the training batch.");
        return;
    }
    ImGui::TextColored(DebuggerBright(), view == 8 ? "Batch request" : "Event details");
    Field("Training", trace.run_id);
    if (session_.training_trace_historical)
        ImGui::TextColored(DebuggerWarning(), "Historical training evidence");
    const auto rows = view == 8 ? Requests(trace) : Window(trace, selected_runtime_event_key_);
    const auto& key = view == 8 ? loader_key_ : selected_runtime_event_key_;
    const Event* selected = rows.empty() || !key.empty() ? nullptr : rows.back();
    for (auto* e : rows)
        if (EventKey(*e) == key)
            selected = e;
    if (!selected) {
        ImGui::TextWrapped(key.empty() ? "No event retained." : "This event has expired.");
        return;
    }
    const auto& e = *selected;
    ImGui::Separator();
    ImGui::TextWrapped("%s", e.stage.c_str());
    ImGui::TextColored(DebuggerTraceStatusColor(e.status), "%s", e.status.c_str());
    ImGui::TextWrapped("%s", Position(e).c_str());
    if (e.sequence)
        Field("Sequence", std::to_string(e.sequence));
    Field("Thread", e.thread_id);
    Field("Time", e.timestamp);
    Timing(e.stage == "TrainingEpochCompleted" ? "Epoch time" : "Host time", e.duration_ms > 0 ? e.duration_ms : -1.f, "Time on the host can include dispatch without device completion");
    Field("Event device", e.stage_backend.empty() ? std::string{} :
          e.stage_backend + ":" + std::to_string(e.stage_device_id) + " " + e.stage_device_name);
    if (e.stage_backend.empty())
        Field("Run device", trace.effective_backend.empty() ? std::string{} :
              trace.effective_backend + ":" + std::to_string(trace.effective_device_id) + " " + trace.effective_device_name);
    if (e.reading) {
        const auto& s = *e.reading;
        Field("Scope", e.metric_scope);
        Field("Loss", ScoreNumber(s.loss));
        if (const auto result = ScoreText(trace.scores.kind, s, e.metric_scope == "batch"); !result.empty())
            Field("Result", result);
        if (!s.detail.empty()) Field("Breakdown", s.detail);
        if (s.step >= 0) Field("Step", std::to_string(s.step));
        if (s.samples) Field("Samples", std::to_string(s.samples));
    } else if (e.stage == "ValidationCompleted" || e.stage == "BestCheckpointUpdated" || e.stage == "CheckpointRestored") {
        Field("Validation loss", ScoreNumber(e.validation_loss));
        ImGui::TextDisabled("Metric type not recorded");
    }
    if (!e.checkpoint_path.empty()) Field("Checkpoint", e.checkpoint_path);
    if (!e.message.empty())
        ImGui::TextWrapped("%s", e.message.c_str());
    ImGui::Separator();
    Field("Host bytes", std::to_string(e.cpu_allocated_bytes));
    Field("Device bytes", std::to_string(e.af_allocated_bytes));
    Field("Locked bytes", std::to_string(e.af_locked_bytes));
    if (view == 8)
        ImGui::TextWrapped("Requests follow the training report interval. The last 64 samples are retained "
                           "independently of other events.");
}

void StudioDebuggerPanel::RenderWatches() {
    RefreshLayerCaptureSource();
    ImGui::BeginChild("##watched");
    if (ui::SecondaryButton(show_health_ ? "Tensor watches" : "Health over time")) show_health_ = !show_health_;
    ImGui::SetItemTooltip("Switch between individual tensor checks and sustained changes over several observations.");
    if (show_health_) {
        RenderHealth();
        ImGui::EndChild();
        return;
    }
    ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Tensor watches");
    SameLineIfFits(182.f);
    if (ui::SecondaryButton("Live breakpoints", true, "Watch the next training run on the worker"))
        section_view_[static_cast<int>(active_section_)] = 7;
    Field("Capture", layer_capture_run_id_);
    if (layer_capture_labels_.size() > 1) {
        ImGui::SetNextItemWidth(std::min(170.f, ImGui::GetContentRegionAvail().x));
        if (ImGui::BeginCombo("##snapshot", layer_capture_label_.c_str())) {
            for (const auto& label : layer_capture_labels_)
                if (ImGui::Selectable(label.c_str(), label == layer_capture_label_))
                    ShowLayerSnapshot(label);
            ImGui::EndCombo();
        }
        RenderSnapshotComparison();
    }
    if (!layer_capture_) {
        ImGui::TextWrapped(
            layer_capture_loading_
                ? "Loading recorded tensors..."
                : "Choose a run with layer capture enabled. Live breakpoints can also pause the next local run.");
        ImGui::EndChild();
        return;
    }
    auto& w = watch_sets_[layer_capture_run_id_];
    if (w.capture != layer_capture_id_) {
        w.offset = 0;
        w.result.clear();
        w.capture = layer_capture_id_;
        w.match.clear();
    }
    bool changed = false;
    ImGui::TextDisabled("Recorded outputs    Read only");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Incoming gradients require a live backward watch. Each output has its own condition.");
    struct Row {
        size_t layer, tensor;
        std::string key, name;
    };
    const auto& layers = layer_capture_->Layers();
    std::vector<Row> rows;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        for (size_t j = 0; j < layer.tensors.size(); ++j) {
            const auto& t = layer.tensors[j];
            if (t.role != CapturedTensorRole::Output)
                continue;
            const int pin = tensor_watch::Pin(layer, t);
            rows.push_back({i, j, tensor_watch::Key(layer, t),
                            std::to_string(i + 1) + "    " + layer.node_name + " #" +
                                std::to_string(layer.node_id) + "    " + t.name +
                                (pin < 0 ? "" : "    Pin " + std::to_string(pin))});
        }
    }
    ImGui::SetNextItemWidth(std::min(310.f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##outputs", "Pin a captured output")) {
        for (const auto& row : rows) {
            ImGui::PushID(row.key.c_str());
            if (ImGui::Selectable(row.name.c_str(), w.pins.contains(row.key))) {
                w.pins[row.key].enabled = true;
                w.selected = row.key;
                w.offset = 0;
                changed = true;
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    SameLineIfFits(96.f);
    if (ui::SecondaryButton("Pin all", !rows.empty(), "Pin all available outputs from this capture")) {
        for (const auto& row : rows)
            w.pins.try_emplace(row.key);
        w.selected = rows.front().key;
        w.offset = 0;
        changed = true;
    }
    SameLineIfFits(118.f);
    if (ui::SecondaryButton("Reset rules", !w.pins.empty(), "Pin a recorded output first")) {
        for (auto& [key, rule] : w.pins) rule = {};
        changed = true;
    }
    if (!w.pins.empty()) {
        ImGui::TextColored(DebuggerMuted(), "Forward capture order");
        bool first = true;
        for (const auto& row : rows) {
            if (!w.pins.contains(row.key)) continue;
            ImGui::PushID(row.key.c_str());
            const auto& call = layers[row.layer];
            const auto label = call.node_name + " #" + std::to_string(call.node_id);
            if (!first) SameLineIfFits(ui::ButtonWidth(label.c_str(), ui::ButtonSize::Small));
            first = false;
            if (ui::GhostButton(label.c_str(), true, nullptr, w.selected == row.key)) {
                w.selected = row.key;
                w.offset = w.match == row.key ? w.match_offset : 0;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Call %zu    %s", call.invocation + 1, row.name.c_str());
            ImGui::PopID();
        }
    }
    size_t missing = 0;
    size_t enabled = 0;
    for (const auto& row : rows) {
        auto it = w.pins.find(row.key);
        if (it == w.pins.end())
            continue;
        ImGui::PushID(row.key.c_str());
        changed |= ImGui::Checkbox("##enable", &it->second.enabled);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Include this output in the scan");
        ImGui::SameLine();
        if (ui::GhostButton(ICON_FA_XMARK, true, "Remove this watch")) {
            if (w.selected == row.key)
                w.selected.clear();
            w.pins.erase(it);
            changed = true;
        } else {
            if (it->second.enabled) ++enabled;
            SameLineIfFits(140.f);
            const float width = ImGui::GetContentRegionAvail().x;
            const bool wide = width > 575.f;
            if (ImGui::Selectable(row.name.c_str(), w.selected == row.key, 0, {wide ? width - 335.f : width, 0})) {
                w.selected = row.key;
                w.offset = 0;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", row.name.c_str());
            if (wide) ImGui::SameLine();
            changed |= studio_page::RuleEditor(it->second, false);
        }
        ImGui::PopID();
    }
    for (auto it = w.pins.begin(); it != w.pins.end();) {
        if (std::any_of(rows.begin(), rows.end(), [&](const Row& row) { return row.key == it->first; })) {
            ++it;
            continue;
        }
        ImGui::PushID(it->first.c_str());
        ImGui::TextWrapped("Node %s    Call or output unavailable",
                           it->first.substr(0, it->first.find('/')).c_str());
        if (ui::SecondaryButton("Remove")) {
            it = w.pins.erase(it);
            changed = true;
        } else {
            if (it->second.enabled) ++missing;
            ++it;
        }
        ImGui::PopID();
    }
    if (changed) {
        w.match.clear();
        w.result.clear();
    }
    if (w.selected.empty() && !w.pins.empty())
        ImGui::TextDisabled("Select a pinned output or pin another output to inspect it.");
    if (missing) ImGui::TextWrapped("%zu enabled output%s unavailable in this snapshot.", missing, missing == 1 ? "" : "s");
    if (ui::PrimaryButton("Scan enabled", enabled > 0, "Enable at least one recorded output")) {
        w.match.clear();
        w.result = "No match in " + std::to_string(enabled) + (enabled == 1 ? " observed output" : " observed outputs");
        try {
            for (const auto& row : rows) {
                const auto it = w.pins.find(row.key);
                if (it == w.pins.end() || !it->second.enabled)
                    continue;
                const auto& t = layers[row.layer].tensors[row.tensor].tensor;
                if (const auto offset = tensor_watch::Match(t, it->second.condition, it->second.threshold)) {
                    w.selected = w.match = row.key;
                    w.offset = w.match_offset = *offset;
                    w.breach = it->second.Breach();
                    w.result =
                        (w.breach ? "First observed breach    " : "First matching call    ") + row.name + "    " + studio_page::Coordinates(t.Shape(), w.offset);
                    break;
                }
            }
        } catch (const std::exception&) {
            w.result = "Scan incomplete. Unable to read a recorded output.";
        }
        if (missing) w.result += "    " + std::to_string(missing) + " unavailable";
    }
    if (!w.match.empty()) {
        SameLineIfFits(135.f);
        if (ui::SecondaryButton("Go to match")) {
            w.selected = w.match;
            w.offset = w.match_offset;
        }
    }
    if (!w.result.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, w.match.empty() ? DebuggerText() :
                              w.breach ? DebuggerDanger() : DebuggerInfo());
        ImGui::TextWrapped("%s", w.result.c_str());
        ImGui::PopStyleColor();
    }
    const auto row = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.key == w.selected; });
    if (row != rows.end() && w.pins.contains(w.selected)) {
        if (selected_layer_ != row->layer || replay_.missing) {
            replay_.playing = false;
            PickLayer(row->layer);
        }
        const auto& layer = layers[row->layer];
        const auto& output = layer.tensors[row->tensor];
        const auto& t = output.tensor;
        ImGui::Separator();
        const auto origin = layer.HasModule() ? "Module " + std::to_string(layer.module_index) : "Graph operation";
        ImGui::TextWrapped("%s    %s    Call %zu", row->name.c_str(), origin.c_str(), layer.invocation + 1);
        if (t.Shape().size() >= 2 && t.NumElements()) {
            const auto& axes = t.Shape();
            const auto batch = axes.size() == 4 ? axes.back() : axes.front();
            if (batch) {
                const auto slot = axes.size() == 4 ? size_t(w.offset) % batch : size_t(w.offset) / (t.NumElements() / batch);
                ImGui::TextDisabled("Evaluation slot %zu of %zu", slot + 1, batch);
            }
        }
        if (tensor_watch::Pin(layer, output) < 0) ImGui::TextDisabled("Captured pin unavailable");
        if (t.NumElements() && t.NumElements() <= INT_MAX) {
            Field("Shape", layer_view::ShapeText(t.Shape()));
            studio_page::Navigate(w.offset, int(t.NumElements()));
            const int base = w.offset / 64 * 64;
            const auto cache_key = std::to_string(w.capture) + "/" + w.selected + "/" + std::to_string(base);
            const auto* prior = compare_capture_ && !compare_label_.empty()
                                    ? tensor_watch::Comparison(*compare_capture_, layer, output)
                                    : nullptr;
            if (watch_page_key_ != cache_key || watch_compare_.lock() != compare_capture_) {
                watch_page_key_ = cache_key;
                watch_compare_ = compare_capture_;
                watch_page_.clear();
                watch_before_.clear();
                try {
                    watch_page_ = layer_view::ReadPage(t, base, false, 0);
                    if (prior)
                        watch_before_ = layer_view::ReadPage(*prior, base, false, 0);
                } catch (const std::exception&) {
                    watch_before_.clear();
                }
            }
            const size_t slot = w.offset - base;
            if (slot < watch_page_.size()) {
                studio_page::Grid(watch_page_.data(), int(watch_page_.size()), base, w.offset, t.Shape(),
                                  w.selected == w.match ? w.match_offset : -1, w.breach, true);
                const auto value = w.offset - base;
                if (prior && value < int(watch_before_.size()))
                    ImGui::TextWrapped("Comparison    %.9g      Change    %+.9g", watch_before_[value],
                                       watch_page_[value] - watch_before_[value]);
                else if (!compare_label_.empty())
                    ImGui::TextWrapped("No compatible value available in this comparison.");
                if (ui::SecondaryButton("Inspect tensor", !shown_training_run_.empty(),
                                        "Open a saved training capture for full tensor replay"))
                    InspectTensor(row->layer, row->tensor, w.offset);
            } else
                ImGui::TextWrapped("Value unavailable.");
        }
    }
    ImGui::EndChild();
}

} // namespace cyxwiz
