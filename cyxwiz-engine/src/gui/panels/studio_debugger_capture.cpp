// Studio Debugger > Layer capture (TOFIX178 6.2d, approved Capture mockup):
// the toolbar control that sets what this session's runs capture, starting
// from the user's defaults in Preferences > Studio Debugger, with the size of
// one snapshot from the compiled model and Save as my default.

#include "studio_debugger_panel.h"
#include "studio_debugger_update.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"
#include "layer_capture_controls.h"

#include "../../core/count_text.h"
#include "../../core/data_input_presentation.h"
#include "../../core/layer_capture_settings.h"
#include "../../core/studio_live_debug.h"
#include "../../core/studio_recording.h"
#include "../../core/debug_sample_source.h"
#include "../../core/loss_node_types.h"
#include "../../core/live_graph_compile.h"
#include "../separate_windows.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include <future>
#include <tuple>
#include <cstdio>
#include "../ui_tokens.h"

#include <imgui.h>

#include <string>

namespace cyxwiz {

namespace {

constexpr const char* kCapturePopup = "StudioDebuggerCapturePopup";

void WrappedNote(const char* text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(DebuggerMuted(), "%s", text);
    ImGui::PopTextWrapPos();
}

}  // namespace

core::StudioDebuggerConfig StudioDebuggerPanel::CaptureSettings() const {
    return capture_session_ ? *capture_session_ : core::EngineConfig::Instance().GetStudioDebugger();
}

void StudioDebuggerPanel::ChangeSessionSettings(const std::function<void(core::StudioDebuggerConfig&)>& change) {
    if (!capture_session_) capture_session_ = core::EngineConfig::Instance().GetStudioDebugger();
    change(*capture_session_);
}

void StudioDebuggerPanel::RenderSaveViewDefaults(
    const char* id, const char* already,
    const std::function<void(const core::StudioDebuggerConfig&, core::StudioDebuggerConfig&)>& copy) {
    auto& engine_config = core::EngineConfig::Instance();
    const core::StudioDebuggerConfig saved = engine_config.GetStudioDebugger();
    core::StudioDebuggerConfig defaults = saved;
    copy(CaptureSettings(), defaults);
    const bool differs = !(defaults == saved);
    if (ui::LinkButton((std::string("Save as my default##") + id).c_str(), differs)) {
        engine_config.SetStudioDebugger(defaults);
        engine_config.Save();
    }
    if (!differs && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", already);
}

namespace {
using namespace layer_capture;

std::string Size(uintmax_t n) {
    char buf[64];
    if (n < 1024) return std::to_string(n) + " B";
    if (n < 1048576)
        std::snprintf(buf, sizeof(buf), "%.2f KiB", double(n) / 1024.);
    else
        std::snprintf(buf, sizeof(buf), "%.2f MiB", double(n) / 1048576.);
    return buf;
}
void Line(const std::string& name, const std::string& value, ImVec4 tone = DebuggerBright()) {
    WrappedNote(name.c_str());
    RightAlignOnLine(ImGui::CalcTextSize(value.c_str()).x);
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(tone, "%s", value.c_str());
    ImGui::PopTextWrapPos();
}
void Warn(const std::string& message) {
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(DebuggerWarning(), "%s", message.c_str());
    ImGui::PopTextWrapPos();
}
std::vector<Request> Enabled(const LiveGraphCompile* live, const core::StudioDebuggerConfig& settings) {
    if (!live || !CapturesAnything(settings, false)) return {};
    std::vector<Request> rows;
    for (const auto& r : live->CaptureRequests()) {
        const bool gradient = r.key.role == "gradient";
        if (r.activation() ? settings.capture_activations
            : gradient     ? settings.capture_gradients && live->Config()->losses.size() <= 1
                           : settings.capture_parameters)
            rows.push_back(r);
    }
    return rows;
}
struct Coverage {
    size_t kept = 0, pending = 0, missed = 0, bytes = 0, omitted = 0;
    std::string Payload() const {
        if (pending) return bytes ? "At least " + Size(bytes) : "Pending";
        return Size(bytes);
    }
};
struct LayerRow {
    std::string label;
    std::vector<size_t> slots;
    Coverage coverage;
    std::optional<size_t> output;
};
struct PreviewData {
    std::vector<CaptureFolder> folders;
    std::optional<CaptureTiming> timing;
    std::string run, label, project;
    bool storage = false;
};
}  // namespace

struct StudioDebuggerPanel::CapturePanel {
    uint64_t revision = 0, seen = 0;
    std::string project;
    std::vector<layer_capture::Key> stars;
    std::vector<layer_capture::Priority> loading_priorities;
    int tab = 0;
    size_t selected = 0;
    std::optional<std::tuple<int, size_t, size_t>> selected_call;
    std::future<PreviewData> query;
    PreviewData data;
    double refresh = 0;

    bool Starred(const Key& key) const { return std::find(stars.begin(), stars.end(), key) != stars.end(); }
    bool Star(const Request& request) {
        const bool on = Starred(request.key);
        const char* tip = on ? "Remove this priority" : "Give this tensor first access to the snapshot limit";
        const bool pressed = ui::GhostButton(ICON_FA_STAR "##priority", true, tip, on);
        ImGui::SetItemTooltip("%s. Priorities follow capture order and do not change live watches.", tip);
        if (pressed) {
            if (on)
                std::erase(stars, request.key);
            else
                stars.push_back(request.key);
        }
        return pressed;
    }
    void History(const std::string& run, const std::string& label, core::StudioDebuggerConfig& settings,
                 bool scheduled) {
        // No directory walks or manifest reads on the UI thread.
        if (query.valid() && query.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            try {
                data = query.get();
            } catch (const std::exception&) {
                data = {};
            }
        }
        const bool storage = tab == 1;
        const bool current = data.project == project && data.run == run && data.label == label && data.storage == storage;
        if (!query.valid() && (!current || ImGui::GetTime() >= refresh)) {
            refresh = ImGui::GetTime() + 3;
            query = std::async(std::launch::async, [owner = project, run, label, storage] {
                PreviewData result;
                result.project = owner;
                result.run = run;
                result.label = label;
                result.storage = storage;
                if (storage) result.folders = ProjectCaptures(owner);
                if (!run.empty() && !label.empty()) result.timing = ReadCaptureTiming(run, label);
                return result;
            });
        }
        if (!current) {
            WrappedNote("Reading saved capture details...");
            return;
        }
        CardHeading(tab == 1 ? "Storage & retention" : "Capture performance");
        if (!run.empty()) Line("Recording", run);
        if (data.timing) {
            const auto& t = *data.timing;
            Line("Snapshot", label);
            Line("Snapshot files", Size(t.files));
            if (t.write_ms >= 0) {
                if (t.samples) Line("Recorded samples", std::to_string(t.samples));
                Line("Recorded tensor payload", Size(t.payload));
                Line("Retained tensors", std::to_string(t.tensors));
                Line("Omitted tensors", std::to_string(t.missed));
                if (t.priorities)
                    Line("Starred tensors retained", std::to_string(t.kept) + " of " + std::to_string(t.priorities));
            }
            if (tab == 2) {
                const auto time = [](double ms) {
                    if (ms < 0) return std::string("Not measured");
                    char buf[48];
                    std::snprintf(buf, sizeof(buf), "%.3f ms", ms);
                    return std::string(buf);
                };
                Line("Evaluation and collection", time(t.evaluation_ms));
                Line("Readback and tensor files", time(t.write_ms));
                WrappedNote(
                    "Host elapsed time. Device work can finish during readback. File time excludes the final index "
                    "write. Local Debug uses its existing pass.");
            }
        } else
            WrappedNote("Open a saved snapshot in Model or Replay to see its recorded costs.");
        if (tab == 2) {
            ImGui::Spacing();
            Line("End-to-end overhead", "No matched baseline", DebuggerMuted());
            WrappedNote(
                "Epoch timing ends before snapshot collection. Compare identical warmed runs with capture off and on, "
                "through the last write. Match the graph, device, seed, samples and steps. Keep backward history "
                "unchanged.");
            return;
        }
        ImGui::Spacing();
        ImGui::TextUnformatted("Keep last N runs");
        ui::NumberField("##retention", &settings.keep_capture_runs, 1, 1000, 1, 112.f,
                        "Count runs in this project, including the next saved run.");
        if (project.empty()) {
            WrappedNote("No verified project. Automatic cleanup is disabled.");
            return;
        }
        size_t at_risk = 0;
        uintmax_t lost = 0;
        auto eligible = [&](size_t i) {
            return scheduled && i + 1 >= static_cast<size_t>(settings.keep_capture_runs) && !data.folders[i].loaded;
        };
        for (size_t i = 0; i < data.folders.size(); ++i)
            if (eligible(i)) {
                ++at_risk;
                lost += data.folders[i].snapshot_bytes;
            }
        Line("Verified capture runs", std::to_string(data.folders.size()));
        if (at_risk)
            Warn("After a new run, " + std::to_string(at_risk) +
                 (at_risk == 1 ? " older run loses " : " older runs lose ") + Size(lost) + " of snapshots.");
        else
            WrappedNote(scheduled ? "No snapshots due for cleanup after one new run." : "No new snapshot planned.");
        WrappedNote(
            "Preview only. Cleanup runs after a successful save. Loaded captures and unverified owners are protected. "
            "Training, preparation, validation and backward history stay on disk.");
        for (size_t i = 0; i < data.folders.size(); ++i) {
            const auto& row = data.folders[i];
            ImGui::Spacing();
            Line(row.run,
                 row.loaded    ? "Loaded"
                 : eligible(i) ? "At risk"
                               : "Keep",
                 eligible(i) ? DebuggerWarning() : DebuggerSuccess());
            Line(std::to_string(row.snapshots) + (row.snapshots == 1 ? " snapshot" : " snapshots"),
                 Size(row.snapshot_bytes));
            if (row.other_bytes) Line(row.records, Size(row.other_bytes), DebuggerMuted());
        }
    }
};

void StudioDebuggerPanel::TrackInputLoad(const std::function<void()>& load) {
    // Only the loader runs between these two reads of the canvas. A real
    // edit between polls must invalidate both watches and priorities.
    const auto panel = capture_panel_;
    const int anchor = marker_.Anchor();
    auto* health_graph = NextHealthGraph();
    if (!current_graph || (!health_graph && anchor < 0 && (!panel || panel->stars.empty()))) {
        load();
        return;
    }
    const auto before = current_graph();
    const bool armed = anchor >= 0 && MatchStudioGraph(marker_.graph, before, anchor).allowed;
    const bool selected = panel && !panel->stars.empty() && panel->project == before.project &&
                          panel->revision && panel->revision == before.revision;
    const int health_anchor = health_graph ? health_graph->nodes.front().id : -1;
    const bool watching = health_graph && MatchStudioGraph(*health_graph, before, health_anchor).allowed;
    load();
    if (!armed && !selected && !watching) return;
    auto after = current_graph();
    const auto revision = after.revision;
    if (!revision || revision == before.revision) return;
    after.revision = before.revision;
    // Only parameter metadata may have changed. Require all pins, edges,
    // node identities and the project to match across the loader call.
    if (armed && MatchStudioGraph(before, after, anchor).allowed) {
        marker_.graph.revision = revision;
        marker_.graph.replay_revision = after.replay_revision;
    }
    if (watching && MatchStudioGraph(before, after, health_anchor).allowed) {
        health_graph->revision = revision;
        health_graph->replay_revision = after.replay_revision;
    }
    if (selected && MatchStudioGraph(before, after, panel->stars.front().node).allowed)
        panel->revision = revision;
}

layer_capture::Selection StudioDebuggerPanel::CaptureSelection() const {
    if (!capture_panel_ || capture_panel_->stars.empty() || !live_compile_ || !current_graph) return {};
    const auto graph = current_graph();
    const auto& panel = *capture_panel_;
    if (!graph.revision || graph.project != panel.project || graph.revision != panel.revision) return {};
    const auto settings = CaptureSettings();
    // A load invalidates the background compile before training can start.
    // Keep the last confirmed selections through that gap. Runtime admission
    // still checks the exact call, port and actual tensor size.
    if (live_compile_->CaptureRequests().empty()) {
        auto prior = panel.loading_priorities;
        std::erase_if(prior, [&](const auto& p) {
            return p.per_sample ? !settings.capture_activations
                                : p.key.role == "gradient" ? !settings.capture_gradients : !settings.capture_parameters;
        });
        return {graph.project, graph.revision, std::move(prior)};
    }
    auto plan = layer_capture::Preview(Enabled(live_compile_, settings), layer_capture::CaptureSamples(settings),
                                       static_cast<size_t>(settings.capture_limit_kib) * 1024, panel.stars);
    return {graph.project, graph.revision, std::move(plan.priorities)};
}

void StudioDebuggerPanel::RenderCaptureControl() {
    core::StudioDebuggerConfig settings = CaptureSettings();
    const bool on = layer_capture::CapturesAnything(settings, false);
    const std::string label = std::string(ICON_FA_LAYER_GROUP " Layer capture: ") + layer_capture::Summary(settings) +
                              (StudioLiveDebug::record_next_runs ? " + pins" : "") + "##StudioDebuggerCapture";
    // Beside the sample stepper when it fits, else on the next line: never clipped.
    ImGui::SameLine(0.0f, 16.0f);
    if (ImGui::GetContentRegionAvail().x < ui::ButtonWidth(label.c_str(), ui::ButtonSize::Small)) ImGui::NewLine();
    if (ui::GhostButton(label.c_str(), true, nullptr, on) || open_capture_requested_) ImGui::OpenPopup(kCapturePopup);
    open_capture_requested_ = false;
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("What this session's Local Debug and training runs keep of every layer");

    if (!ImGui::IsPopupOpen(kCapturePopup)) return;
    const auto* vp = ImGui::GetWindowViewport();
    const float w = std::min(1460.f, vp->WorkSize.x * .94f), h = std::min(870.f, vp->WorkSize.y * .88f);
    // Keep the popup and its controls on the same native window as a detached debugger.
    ::gui::NextWindowFollowsCurrent();
    ImGui::SetNextWindowSize({w, h});
    ImGui::SetNextWindowPos(vp->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
    if (!ImGui::BeginPopup(kCapturePopup, ImGuiWindowFlags_NoSavedSettings)) return;
    if (!capture_panel_) capture_panel_ = std::make_shared<CapturePanel>();
    auto& state = *capture_panel_;
    if (ImGui::IsWindowAppearing()) RefreshLayerCaptureSource();
    if (ImGui::IsWindowAppearing() || (live_compile_ && state.seen != live_compile_->ResultSerial())) {
        const auto graph = current_graph ? current_graph() : StudioRecording{};
        if (graph.project != state.project || graph.revision != state.revision) {
            state.stars.clear();
            state.loading_priorities.clear();
            state.selected = 0;
            state.selected_call.reset();
        }
        state.project = graph.project;
        state.revision = graph.revision;
        state.seen = live_compile_ ? live_compile_->ResultSerial() : 0;
        state.refresh = 0;
    }
    CardHeading(ICON_FA_LAYER_GROUP " Layer capture");
    RightAlignOnLine(ui::ButtonWidth("Close", ui::ButtonSize::Small));
    if (ui::SecondaryButton("Close")) ImGui::CloseCurrentPopup();
    if (run_in_progress_) WrappedNote("The active run keeps its original settings. Edits apply to the next run.");
    const bool wide = ImGui::GetContentRegionAvail().x >= 1080.f;
    const float side = wide ? std::clamp(ImGui::GetContentRegionAvail().x * .22f, 250.f, 330.f) : 0.f;
    const float height = wide ? std::max(120.f, ImGui::GetContentRegionAvail().y) : 0.f;
    auto begin = [&](const char* name, float width) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, DebuggerPanelBg());
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12, 12));
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.f);
        ImGui::BeginChild(name, {width, height},
                          ImGuiChildFlags_AlwaysUseWindowPadding | (wide ? 0 : ImGuiChildFlags_AutoResizeY));
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
    };
    auto end = [] { ImGui::EndChild(); };
    begin("NextRun", side);
    if (wide || ImGui::CollapsingHeader("Next run")) {
        if (wide) CardHeading("Next run");
        if (RenderLayerCaptureControls(settings)) capture_session_ = settings;
        ImGui::Spacing();
        ImGui::Checkbox("Record backward history", &StudioLiveDebug::record_next_runs);
        ImGui::SetItemTooltip("Record training samples in this session. Sparse CSR saves row details only. Preference training is excluded.");
        studio_update::CaptureOption();
        if (ui::LinkButton(ICON_FA_CHART_LINE "  Rolling capture")) {
            SelectSection(StudioDebuggerSection::Runtime);
            section_view_[static_cast<int>(active_section_)] = 7;
            rolling_open_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SetItemTooltip("Open Breakpoints to plan an independent interval around an enabled pin watch.");
        if (ImGui::TreeNode("History limits")) {
            WrappedNote(
                "Epochs 1-8. Training batch 1 stores up to 512 observations and 128 values per pin. Sample Trace saves "
                "up to 128 validation rows per epoch including row IDs, splits, transforms, targets, predictions and "
                "supported loss terms. Device reads can slow these batches.");
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Session defaults")) {
            const char* colours[]{"Heat", "Grayscale"};
            int colour = settings.feature_map_colour == core::FeatureMapColour::Grayscale ? 1 : 0;
            ImGui::TextUnformatted("Feature maps");
            SubViewSelector("##capture_colour", colours, 2, &colour);
            settings.feature_map_colour = colour ? core::FeatureMapColour::Grayscale : core::FeatureMapColour::Heat;
            auto& config = core::EngineConfig::Instance();
            const auto saved = config.GetStudioDebugger();
            const bool differs = !(settings == saved);
            if (differs) capture_session_ = settings;
            if (ui::SecondaryButton("Save as my default", differs, "Already using these defaults")) {
                config.SetStudioDebugger(settings);
                config.Save();
                capture_session_.reset();
            }
            if (ui::LinkButton("Use my defaults", differs)) {
                capture_session_.reset();
                settings = saved;
            }
            WrappedNote("Includes limits and feature-map colour. Priorities stay with this graph in this session.");
            ImGui::TreePop();
        }
    } else
        WrappedNote(layer_capture::Summary(settings).c_str());
    end();
    if (wide) ImGui::SameLine();
    const float inspector = std::clamp(w * .25f, 290.f, 370.f);
    begin("Budget", wide ? ImGui::GetContentRegionAvail().x - inspector - ImGui::GetStyle().ItemSpacing.x : 0.f);
    const char* tabs[]{"Plan", "Storage & retention", "Performance"};
    SubViewSelector("##capture_tab", tabs, 3, &state.tab);
    ImGui::Spacing();
    auto requests = Enabled(live_compile_, settings);
    const auto* config = live_compile_ && live_compile_->UpToDate() ? live_compile_->CleanConfig() : nullptr;
    const bool training = settings.capture_when == core::LayerCaptureWhen::Training;
    const bool compare_rows = config && LossComparesRows(config->loss_type);
    const auto count = !training && compare_rows ? kDebugComparisonRows : layer_capture::CaptureSamples(settings);
    const auto cap = static_cast<size_t>(settings.capture_limit_kib) * 1024;
    const auto result = layer_capture::Preview(requests, count, cap, state.stars);
    const bool multi = config && config->losses.size() > 1;
    std::vector<LayerRow> layers;
    std::map<std::tuple<int, size_t, size_t>, size_t> by_call;
    Coverage totals[3]{};
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& r = requests[i];
        auto [it, inserted] = by_call.try_emplace(std::make_tuple(r.key.node, r.key.module, r.key.call), layers.size());
        if (inserted) {
            layers.emplace_back();
            layers.back().label = (r.layer.empty() ? "Graph operation" : r.layer) + " #" + std::to_string(r.key.node);
            if (r.key.call) layers.back().label += "  Call " + std::to_string(r.key.call + 1);
        }
        auto& row = layers[it->second];
        row.slots.push_back(i);
        if (r.key.role == "output" && !row.output) row.output = i;
        auto add = [&](Coverage& c) {
            if (result.fit[i] == Fit::Kept) {
                ++c.kept;
                c.bytes += *r.Bytes(count);
            } else if (result.fit[i] == Fit::Pending)
                ++c.pending;
            else {
                ++c.omitted;
                if (state.Starred(r.key)) ++c.missed;
            }
        };
        add(row.coverage);
        add(totals[r.activation() ? 0 : r.key.role == "gradient" ? 2 : 1]);
    }
    if (state.selected_call) {
        const auto match = by_call.find(*state.selected_call);
        state.selected = match != by_call.end() ? match->second : 0;
    }
    if (state.selected >= layers.size()) state.selected = 0;
    if (state.tab != 0) {
        const auto before = settings.keep_capture_runs;
        state.History(layer_capture_run_id_, layer_capture_label_, settings, !requests.empty());
        if (before != settings.keep_capture_runs) capture_session_ = settings;
    } else if (settings.capture_when == core::LayerCaptureWhen::Off) {
        WrappedNote("Evaluation snapshots are off. Backward history and saved recordings remain available.");
    } else if (!live_compile_ || live_compile_->CaptureRequests().empty()) {
        if (!live_compile_)
            WrappedNote("This pipeline has no trainable model to plan. Saved snapshots remain available.");
        else if (!live_compile_->UpToDate() || live_compile_->ParametersCounting())
            WrappedNote("Checking the current graph and its tensor shapes...");
        else if (!config)
            WrappedNote("Open the compile report to resolve graph errors before estimating tensor sizes.");
        else
            WrappedNote("The compiler could not build a layer inventory. Review the model and input shapes.");
    } else if (requests.empty()) {
        WrappedNote(
            multi ? "Multiple training losses cannot supply evaluation gradients. Choose activations or parameters."
                  : "Select a tensor type to estimate the next snapshot.");
    } else {
        CardHeading("Snapshot budget");
        if (multi)
            Warn("Multiple training losses. Evaluation gradients are unavailable. Local Debug requires one loss.");
        Coverage total;
        total.bytes = result.used;
        total.pending = result.pending;
        Line("Per snapshot", total.Payload());
        Line("Limit", Size(cap));
        ImGui::ProgressBar(static_cast<float>(result.used) / static_cast<float>(cap), {-1.f, 9.f}, "");
        Line("Activations", totals[0].Payload(), DebuggerInfo());
        Line("Parameters and state", totals[1].Payload(), DebuggerAccentText());
        Line("Parameter gradients", multi ? "Unavailable" : totals[2].Payload(), DebuggerSuccess());
        Line("Confirmed", std::to_string(result.kept) + " of " + std::to_string(requests.size()));
        if (result.pending) Line("Pending", std::to_string(result.pending), DebuggerWarning());
        if (result.kept + result.pending < requests.size())
            Line("Over budget", std::to_string(requests.size() - result.kept - result.pending), DebuggerWarning());
        if (training && config) {
            const auto epochs = layer_capture::SnapshotEpochs(settings.capture_every_epochs, config->epochs);
            total.bytes *= epochs.size();
            Line("Planned payload", epochs.empty() ? "Run length pending" : total.Payload());
            if (!epochs.empty()) {
                std::string schedule;
                for (size_t i = 0; i < epochs.size(); ++i) {
                    if (i == 8 && epochs.size() > 10) {
                        schedule += " ...";
                        i = epochs.size() - 1;
                    }
                    schedule += " " + std::to_string(epochs[i]);
                }
                ImGui::TextWrapped("Snapshot epochs%s", schedule.c_str());
            }
        }
        if (training || !compare_rows)
            WrappedNote(count == 1 ? "One picked sample."
                                   : "Up to eight samples. At the end of the dataset only the picked item may fit.");
        if (compare_rows) {
            ImGui::TextWrapped("Local Debug compares up to %zu rows from the same split for this loss. %s",
                               kDebugComparisonRows, training ? "This plan shows training snapshots."
                                                             : "The plan uses the maximum row count.");
        }
        if (ImGui::TreeNode("Size breakdown and assumptions")) {
            WrappedNote(
                "Compiled shapes before evaluation. Each call counts both ends of a connection. Dynamic shapes, "
                "optional branches and actual gradients can change totals. The limit covers tensor payload only. File "
                "headers, backward history and device memory usage are separate.");
            if (training)
                WrappedNote(
                    "Includes the final epoch, even after early stopping. Cross-validation and search runs skip these "
                    "snapshots.");
            ImGui::TreePop();
        }
        ImGui::Spacing();
        CardHeading("Layer coverage");
        if (!state.stars.empty()) {
            Line("Starred tensors confirmed",
                 std::to_string(result.confirmed_stars) + " of " + std::to_string(result.priorities.size()));
            if (result.missed)
                Warn(
                    "A starred tensor exceeds the remaining limit. Stars compete in capture order, regardless of click "
                    "order.");
            if (ImGui::TreeNode("Priority order")) {
                if (result.priorities.empty()) WrappedNote("Enable the starred tensor types to include them again.");
                size_t rank = 0;
                for (size_t j = 0; j < requests.size(); ++j) {
                    const auto& r = requests[j];
                    if (!state.Starred(r.key)) continue;
                    const auto& key = r.key;
                    const auto title = std::to_string(++rank) + ". " + r.layer + " #" + std::to_string(key.node);
                    const auto tensor = key.role == key.name ? key.name : key.role + " " + key.name;
                    ImGui::TextWrapped("%s", title.c_str());
                    const auto fit = result.fit[j];
                    Line(tensor,
                         fit == Fit::Kept      ? "Fits"
                         : fit == Fit::Pending ? "Pending"
                                               : "Over budget",
                         fit == Fit::Kept ? DebuggerSuccess() : DebuggerWarning());
                }
                ImGui::TreePop();
            }
            if (ui::LinkButton("Clear priorities")) state.stars.clear();
        }
        WrappedNote("Star a layer output or select a layer to prioritize individual tensors.");
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& row = layers[i];
            const auto& c = row.coverage;
            ImGui::PushID(static_cast<int>(i));
            if (row.output) {
                if (state.Star(requests[*row.output])) state.selected = i;
                ImGui::SameLine();
            }
            if (ImGui::Selectable(row.label.c_str(), i == state.selected, ImGuiSelectableFlags_NoAutoClosePopups))
                state.selected = i;
            ImGui::SetItemTooltip("%s. Show planned tensors for this call.", row.label.c_str());
            std::string status = std::to_string(c.kept) + " confirmed";
            if (c.pending) status += "   " + std::to_string(c.pending) + " pending";
            if (c.omitted) status += "   " + std::to_string(c.omitted) + " omitted";
            Line(status, c.Payload(), c.pending || c.omitted ? DebuggerWarning() : DebuggerBright());
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                                  c.omitted || c.pending ? DebuggerWarning() : DebuggerAccent());
            ImGui::ProgressBar(static_cast<float>(c.kept) / row.slots.size(), {-1.f, 3.f}, "");
            ImGui::PopStyleColor();
            ImGui::SetItemTooltip("Confirmed whole tensors out of all requests for this call.");
            if (c.missed) Warn(ICON_FA_STAR " Starred tensor over budget");
            ImGui::PopID();
        }
    }
    end();
    if (wide) ImGui::SameLine();
    begin("CaptureInspector", 0);
    CardHeading("Inspector");
    if (!layers.empty()) {
        const auto& row = layers[state.selected];
        const auto& first = requests[row.slots.front()].key;
        state.selected_call = std::make_tuple(first.node, first.module, first.call);
        ImGui::TextWrapped("%s", row.label.c_str());
        Line("Planned payload", row.coverage.Payload());
        Line("Confirmed", std::to_string(row.coverage.kept));
        if (row.coverage.pending) Line("Pending", std::to_string(row.coverage.pending), DebuggerWarning());
        if (row.coverage.omitted) Line("Omitted", std::to_string(row.coverage.omitted), DebuggerWarning());
        if (row.output) {
            const auto& output = requests[*row.output];
            if (ui::SecondaryButton(state.Starred(output.key) ? "Remove output priority" : "Prioritize output")) {
                if (state.Starred(output.key))
                    std::erase(state.stars, output.key);
                else
                    state.stars.push_back(output.key);
            }
            ImGui::SetItemTooltip("Reserve this output before unstarred tensors. This does not arm a live watch.");
        }
        WrappedNote("Planned tensors");
        for (size_t i : row.slots) {
            ImGui::PushID(static_cast<int>(i));
            const auto& r = requests[i];
            state.Star(r);
            ImGui::SameLine();
            const auto name = r.key.role == r.key.name ? r.key.name : r.key.role + "  " + r.key.name;
            ImGui::TextWrapped("%s", name.c_str());
            std::string dims;
            for (auto dim : r.shape) dims += (dims.empty() ? "" : " x ") + std::to_string(dim);
            if (r.activation()) dims += " per sample";
            if (r.width) dims += "  (" + std::to_string(r.width * 8) + " bit)";
            if (r.key.pin >= 0) dims += "  Pin " + std::to_string(r.key.pin);
            const auto bytes = r.Bytes(count);
            const auto fit = result.fit[i];
            Line(fit == Fit::Kept      ? "Fits"
                 : fit == Fit::Pending ? "Pending"
                                       : "Over budget",
                 bytes ? Size(*bytes) : "Unknown", fit == Fit::Kept ? DebuggerSuccess() : DebuggerWarning());
            WrappedNote(bytes ? dims.c_str() : "Shape unresolved");
            ImGui::PopID();
        }
        if (layer_capture_ && layer_capture_->Options().selection.revision == state.revision && state.revision &&
            layer_capture_->Options().selection.project == state.project) {
            const auto& saved = layer_capture_->Layers();
            for (size_t i = 0; i < saved.size(); ++i) {
                if (saved[i].node_id != first.node || saved[i].module_index != first.module ||
                    saved[i].invocation != first.call)
                    continue;
                if (ui::SecondaryButton("Recorded views")) {
                    PickLayer(i);
                    SelectSection(StudioDebuggerSection::Model);
                    section_view_[static_cast<int>(active_section_)] = 0;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::SetItemTooltip(
                    "Open the matching saved call in Model. The next plan does not modify the recording.");
                break;
            }
        }
    } else
        WrappedNote("Select a capture type and compile the graph to see its calls.");
    end();
    if (state.stars.empty()) state.loading_priorities.clear();
    else if (!requests.empty()) {
        state.loading_priorities.clear();
        for (const auto& row : requests)
            if (state.Starred(row.key))
                state.loading_priorities.push_back({row.key, row.Bytes(1).value_or(0), row.activation()});
    }
    ImGui::EndPopup();
}

}  // namespace cyxwiz
