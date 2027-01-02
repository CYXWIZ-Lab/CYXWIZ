#include "../ui_tokens.h"
#include "../separate_windows.h"
#include "../ui_widgets.h"
#include "studio_debugger_panel.h"
#include "../../core/saved_run_revision.h"
#include "../../core/studio_optimizer_presentation.h"
#include "../../core/studio_capture_device.h"
#include "../../core/tensor_watch.h"
#include "studio_debugger_colors.h"
#include "studio_debugger_widgets.h"
#include "../../core/studio_pin_presentation.h"
#include "../ui_buttons.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdio>
#include <memory>

namespace cyxwiz {

namespace {

// Use the release position too, so a quick drag between rendered frames
// still commits its final size. Keep the grip visible on a dark background.
float PaneGrip(const char* id, ImVec2 size, bool vertical) {
    ImGui::InvisibleButton(id, size);
    const auto pos = ImGui::GetItemRectMin();
    const float x = pos.x + size.x * .5f;
    const float y = pos.y + size.y * .5f;
    const float half = std::min(29.f, (vertical ? size.y : size.x) * .4f);
    const bool active = ImGui::IsItemActive();
    const bool hover = ImGui::IsItemHovered();
    ImGui::GetWindowDrawList()->AddLine(
        vertical ? ImVec2(x, y - half) : ImVec2(x - half, y),
        vertical ? ImVec2(x, y + half) : ImVec2(x + half, y),
        DebuggerU32(active || hover ? DebuggerAccentText() : DebuggerFaint()), 3.f);
    if (active || hover)
        ImGui::SetMouseCursor(vertical ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("Drag to resize. Set an exact size in Settings.");
    const bool released = ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(ImGuiMouseButton_Left);
    if (!active && !released) return 0.f;
    const auto mouse = ImGui::GetMousePos();
    if (!ImGui::IsMousePosValid(&mouse)) return 0.f;
    const float delta = vertical ? x - mouse.x : y - mouse.y;
    if (!ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
        (!released || (delta > -5.f && delta < 5.f))) return 0.f;
    return delta;
}

struct RunModeOption {
    StudioDebuggerRunMode mode;
    const char* icon;
    const char* scope;
    const char* description;
};

constexpr std::array<RunModeOption, 5> kRunModeOptions = {{
    {StudioDebuggerRunMode::FullWorkflow, ICON_FA_LIST_CHECK, "Run all checks",
     "Compile and check the graph once, run supported Smoke and Local checks, then inspect runtime evidence. "
     "Skipped checks or missing runtime events mean partial coverage."},
    {StudioDebuggerRunMode::Preflight, ICON_FA_CHECK_DOUBLE, "Check readiness",
     "Check the graph, data setup, shapes and loss. On images, enable Data Pipeline Check to prepare "
     "one Train batch and stop before the first model layer."},
    {StudioDebuggerRunMode::LocalDebug, ICON_FA_BUG, "Inspect one model step",
     "Inspect the selected sample, layers, loss, gradients and optimizer in one isolated step. "
     "Check the sample source for synthetic input. Timings measure elapsed host time."},
    {StudioDebuggerRunMode::SmokeRun, ICON_FA_FLASK, "Test real batches",
     "Try real Train batches on a temporary model. Inspect shapes, loss, gradients and optimizer steps in Data. "
     "The final count rounds up to a batch, limited by available Train data."},
    {StudioDebuggerRunMode::RuntimeTrace, ICON_FA_CHART_LINE, "Inspect past activity",
     "Inspect existing training events, transfers, synchronizations, fallbacks and crash evidence. "
     "No model runs. A saved training summary can lack runtime events."}
}};

const RunModeOption& GetRunModeOption(StudioDebuggerRunMode mode) {
    const auto option = std::find_if(
        kRunModeOptions.begin(), kRunModeOptions.end(),
        [mode](const RunModeOption& candidate) { return candidate.mode == mode; });
    return option == kRunModeOptions.end() ? kRunModeOptions.front() : *option;
}

std::string CompactRunLabel(const std::string& run_id) {
    // Lead with the same short ID used in the list. A narrow saved-run
    // control otherwise clips the timestamp and only shows the graph hash.
    return "#" + run_id.substr(run_id.size() > 6 ? run_id.size() - 6 : 0);
}

const char* StepIcon(StudioDebuggerStepState state) {
    switch (state) {
        case StudioDebuggerStepState::Passed: return ICON_FA_CIRCLE_CHECK;
        case StudioDebuggerStepState::Warning: return ICON_FA_TRIANGLE_EXCLAMATION;
        case StudioDebuggerStepState::Failed: return ICON_FA_CIRCLE_XMARK;
        case StudioDebuggerStepState::Running: return ICON_FA_SPINNER;
        case StudioDebuggerStepState::Stopped: return ICON_FA_CIRCLE_PAUSE;
        case StudioDebuggerStepState::Skipped:
        case StudioDebuggerStepState::Unsupported: return ICON_FA_MINUS;
        case StudioDebuggerStepState::Pending: return ICON_FA_CIRCLE;
    }
    return ICON_FA_CIRCLE;
}

ImVec4 StepColor(StudioDebuggerStepState state) {
    if (state == StudioDebuggerStepState::Pending) {
        return DebuggerFaint();
    }
    return DebuggerToneColor(StudioDebuggerStepStateTone(state));
}

std::string FormatSecondsShort(double seconds) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), seconds < 10.0 ? "%.1f s" : "%.0f s", seconds);
    return buffer;
}

} // namespace

void StudioDebuggerPanel::SelectSection(StudioDebuggerSection section) {
    compact_pane_ = CompactPane::Workspace;
    inspector_pending_ = false;
    if (active_section_ == section) {
        return;
    }

    replay_.playing = false;
    replay_.controlled.reset();
    replay_.experiment = false;
    replay_.gradient.reset();
    replay_.paired.reset();
    replay_.check_gradient = false;
    replay_.check_pair = false;
    active_section_ = section;
    switch (section) {
        case StudioDebuggerSection::Overview:
            active_lens_ = StudioDebuggerLens::Overview;
            break;
        case StudioDebuggerSection::Data:
            active_lens_ = StudioDebuggerLens::Preprocessing;
            break;
        case StudioDebuggerSection::Replay:
            active_lens_ = StudioDebuggerLens::Overview;
            show_inspector_ = true;
            break;
        case StudioDebuggerSection::Model:
            active_lens_ = StudioDebuggerLens::Shapes;
            break;
        case StudioDebuggerSection::Training:
            if (shown_training_run_.empty()) section_view_[static_cast<int>(section)] = 2;
            active_lens_ = StudioDebuggerLens::Values;
            break;
        case StudioDebuggerSection::Runtime:
            active_lens_ = StudioDebuggerLens::Runtime;
            break;
        case StudioDebuggerSection::Diagnostics:
            active_lens_ = StudioDebuggerLens::StudioEvents;
            break;
    }
}

void StudioDebuggerPanel::RenderSampleStepper() {
    const bool running = run_in_progress_;
    ImGui::BeginGroup();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(DebuggerMuted(), "Sample");
    ImGui::SameLine(0.0f, 6.0f);
    if (ui::SecondaryButton(ICON_FA_MINUS "##StudioDebuggerSampleDown",
                            !running && selected_sample_index_ > 0,
                            running ? "Locked while a run is active" : "First sample")) {
        selected_sample_index_ = std::max(0, selected_sample_index_ - 1);
    }
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::BeginDisabled(running);
    ui::NumberField("##DebugSample", &selected_sample_index_, 0, 1000000000, 0, 78.f,
                    "Zero-based sample used for the next Local Debug run");
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, 4.0f);
    if (ui::SecondaryButton(ICON_FA_PLUS "##StudioDebuggerSampleUp", !running && selected_sample_index_ < 1000000000,
                            "Locked while a run is active")) {
        ++selected_sample_index_;
    }
    ImGui::EndGroup();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(
            "Local Debug starts with this dataset item. Batch capture normally includes following items.\n"
            "Losses that compare rows use up to 32 items from the selected split instead.\n"
            "Changing Sample leaves the Smoke Run set unchanged.");
    }
}

void StudioDebuggerPanel::RenderRunControls(bool running) {
    using Mode = StudioDebuggerRunMode;
    RefreshSmokeCapability();
    const bool smoke_unavailable = smoke_capability_known_ && !smoke_capability_.supported;
    const auto label = [](Mode mode) {
        return std::string(GetRunModeOption(mode).icon) + "  " + StudioDebuggerRunModeLabel(mode);
    };
    const auto explain = [&](Mode mode) {
        ImGui::TextColored(DebuggerBright(), "%s", label(mode).c_str());
        ImGui::TextWrapped("%s", GetRunModeOption(mode).description);
        if (smoke_unavailable && (mode == Mode::SmokeRun || mode == Mode::FullWorkflow)) {
            ImGui::TextWrapped("%s %s", smoke_capability_.reason.c_str(), smoke_capability_.alternative.c_str());
        } else if (!smoke_capability_.local_refusal.empty() && mode == Mode::LocalDebug) {
            ImGui::TextWrapped("%s", smoke_capability_.local_refusal.c_str());
        } else if (mode == Mode::Preflight && !smoke_capability_.image_pipeline) {
            ImGui::TextWrapped("This configuration check stops before reading a batch.");
        }
    };
    const auto tip = [&](Mode mode) {
        if (!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled) &&
            !(ImGui::IsItemFocused() && ImGui::GetIO().NavVisible)) return;
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 25.f);
        explain(mode);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    };
    ImGui::BeginDisabled(running || load_in_progress_);
    ImGui::SetNextItemWidth(std::min(201.f, ImGui::GetContentRegionAvail().x));
    const float minimum = std::max(275.f,ImGui::GetFontSize()*18.f);
    ImGui::SetNextWindowSizeConstraints({minimum,0.f},{FLT_MAX,FLT_MAX});
    if (ImGui::BeginCombo("##StudioDebuggerRunMode", label(run_mode_).c_str())) {
        for (const auto& option : kRunModeOptions) {
            ImGui::PushID(static_cast<int>(option.mode));
            const bool selected = option.mode == run_mode_;
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const float line = ImGui::GetTextLineHeight();
            const float height = line*2 + 18.f;
            const float width = std::max(1.f,ImGui::GetContentRegionAvail().x - 48.f);
            if (ImGui::Selectable("##mode",selected,0,{width,height})) {
                run_mode_ = option.mode;
                ShowRunPlan();
            } else tip(option.mode);
            if (selected) ImGui::SetItemDefaultFocus();
            auto* draw = ImGui::GetWindowDrawList();
            draw->AddText({pos.x+8,pos.y+7+line*.5f},DebuggerU32(DebuggerAccentText()),option.icon);
            draw->AddText({pos.x+36,pos.y+6},DebuggerU32(DebuggerBright()),StudioDebuggerRunModeLabel(option.mode));
            draw->AddText({pos.x+36,pos.y+line+10},DebuggerU32(DebuggerMuted()),option.scope);
            ImGui::SameLine();
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (height-ImGui::GetFrameHeight())*.5f);
            if (ui::GhostButton(ICON_FA_CIRCLE_INFO "##details")) ImGui::OpenPopup("ExplainMode");
            tip(option.mode);
            if (ImGui::BeginPopup("ExplainMode")) {
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.f);
                explain(option.mode);
                ImGui::PopTextWrapPos();
                ImGui::EndPopup();
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    } else tip(run_mode_);
    ImGui::EndDisabled();
    SameLineIfFits(45.f);
    if (ui::GhostButton(ICON_FA_CIRCLE_INFO "##modeHelp")) ImGui::OpenPopup("Run mode help");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("What does this mode check?");
    if (ImGui::BeginPopup("Run mode help")) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.f);
        explain(run_mode_);
        ImGui::PopTextWrapPos();
        ImGui::EndPopup();
    }
    SameLineIfFits(120.f);
    const bool smoke_blocked = run_mode_ == StudioDebuggerRunMode::SmokeRun && smoke_unavailable;
    const bool local_blocked = run_mode_ == StudioDebuggerRunMode::LocalDebug && !smoke_capability_.local_refusal.empty();
    const char* run_reason = load_in_progress_ ? "Opening a saved recording" : running ? "A run is active"
        : !run_debug_callback_ ? "The graph editor is not available"
        : local_blocked ? smoke_capability_.local_refusal.c_str()
        : smoke_blocked ? smoke_capability_.reason.c_str()
        : nullptr;
    if (running) {
        if (ui::DangerButton(stop_requested_ ? ICON_FA_STOP " Stopping##StudioDebuggerStop"
                                            : ICON_FA_STOP " Stop##StudioDebuggerStop",
                             !stop_requested_, "Stopping after the current step")) RequestStop();
    } else if (ui::PrimaryButton(has_session_ && run_mode_ == session_.mode
                                     ? ICON_FA_PLAY " Run again##StudioDebuggerRun"
                                     : ICON_FA_PLAY " Run##StudioDebuggerRun",
                                 !run_reason, run_reason, ui::ButtonSize::Small)) {
        StartRun(run_mode_, selected_sample_index_);
    }
    const char* scope = run_mode_ == Mode::RuntimeTrace ? "Evidence only" :
                        run_mode_ == Mode::LocalDebug ? "One isolated step" :
                        run_mode_ == Mode::Preflight ? (check_pipeline_ && smoke_capability_.image_pipeline
                            ? "One Train batch · data only" : "Configuration only") :
                        run_mode_ == Mode::FullWorkflow ? "All supported checks" : "Train only · temporary model";
    SameLineIfFits(ImGui::CalcTextSize(scope).x);
    ImGui::TextDisabled("%s", scope);
}

void StudioDebuggerPanel::RenderToolbar() {
    const bool running = run_in_progress_;
    bool open_options_popup = false;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));

    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerBright());
    ImGui::TextUnformatted(ICON_FA_BUG "  Studio Debugger");
    ImGui::PopStyleColor();

    // Saved runs and options, right-aligned when they fit.
    const float saved_width = std::clamp(ImGui::GetContentRegionAvail().x * .23f, 155.0f, 265.0f);
    const char* runs_label = ICON_FA_CLOCK_ROTATE_LEFT " Saved runs";
    const char* settings_label = ICON_FA_GEAR " Settings##StudioDebuggerOptions";
    const float gear_width = ui::ButtonWidth(settings_label, ui::ButtonSize::Small);
    const char* const full_label = full_size_ ? ICON_FA_COMPRESS "##StudioDebuggerFullSize"
                                              : ICON_FA_EXPAND "##StudioDebuggerFullSize";
    const float full_width = ui::ButtonWidth(full_label, ui::ButtonSize::Small);
    RightAlignOnLine(saved_width + full_width + gear_width + ui::ButtonWidth(runs_label, ui::ButtonSize::Small)
                     + 3.0f * ImGui::GetStyle().ItemSpacing.x);
    const bool locked = RecordingBusy();
    if (ui::GhostButton(runs_label, !locked, "Wait for the active run or load")) BrowseRuns();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Browse and compare saved training and debugger runs");
    SameLineIfFits(saved_width);
    std::string saved_preview = !shown_training_run_.empty()
        ? "Training " + CompactRunLabel(shown_training_run_) : session_.run_id.empty()
        ? std::string("Choose recording") : CompactRunLabel(session_.run_id);
    if (shown_training_run_.empty() && !session_.run_id.empty()) {
        const auto full = saved_preview + "  " + StudioDebuggerRunModeLabel(session_.mode);
        if (ImGui::CalcTextSize(full.c_str()).x + ImGui::GetFrameHeight() +
            2 * ImGui::GetStyle().FramePadding.x <= saved_width) saved_preview = full;
    }
    ImGui::BeginDisabled(RecordingBusy());
    ImGui::SetNextItemWidth(saved_width);
    ImGui::SetNextWindowSizeConstraints(ImVec2(330.f, 0.f), ImVec2(580.f, 430.f));
    if (ImGui::BeginCombo("##StudioDebuggerSavedRun", saved_preview.c_str())) {
        if (ImGui::IsWindowAppearing() && (!history_loaded_ || history_scope_ != RunScope()))
            RequestRunHistoryRefresh();
        if (history_refresh_in_progress_ && session_.run_history.empty()) {
            ImGui::TextColored(DebuggerMuted(), "Loading saved runs...");
        } else if (history_failed_) {
            ImGui::TextWrapped("Could not read recordings. Retry in Saved runs.");
        } else if (session_.run_history.empty() && training_run_rows_.empty()) {
            ImGui::TextColored(DebuggerMuted(), "No saved debugger runs.");
        }
        for (const auto& row : training_run_rows_) {
            ImGui::PushID(row.run_id.c_str());
            // A project can save several runs in the same minute.
            const auto suffix = row.run_id.size() > 6 ? row.run_id.substr(row.run_id.size()-6) : row.run_id;
            const std::string title = "Training  " + row.when + "  #" + suffix;
            if (ImGui::Selectable(title.c_str(), row.run_id == shown_training_run_)) {
                ShowTrainingRun(row.run_id);
                const int view = section_view_[static_cast<int>(active_section_)];
                if (active_section_ != StudioDebuggerSection::Replay &&
                    !(active_section_ == StudioDebuggerSection::Runtime && (view == 2 || view == 9 || (view == 7 && rolling_open_)))) {
                    SelectSection(StudioDebuggerSection::Model);
                    section_view_[static_cast<int>(active_section_)] = 0;
                }
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s", row.run_id.c_str(), row.detail.c_str());
            ImGui::PopID();
        }
        for (const auto& run : session_.run_history) {
            ImGui::PushID(run.run_id.c_str());
            const bool selected = shown_training_run_.empty() && run.run_id == session_.run_id;
            ImGui::PushStyleColor(ImGuiCol_Text, run.success ? DebuggerSuccess() : DebuggerWarning());
            ImGui::TextUnformatted(run.success ? ICON_FA_CIRCLE_CHECK : ICON_FA_CIRCLE_EXCLAMATION);
            ImGui::PopStyleColor();
            ImGui::SameLine();
            const std::string label = run.summary.substr(0, run.summary.find(": ")) + "    " +
                CompactRunLabel(run.run_id) +
                (run.run_id == current_run_id_ ? "  (latest)" : "");
            if (ImGui::Selectable(label.c_str(), selected)) {
                LoadStoredRun(run.run_id);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s\n%s\n%s", run.run_id.c_str(), run.timestamp.c_str(),
                                  run.summary.c_str());
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Choose a recording\n%s", (shown_training_run_.empty() ? session_.run_id : shown_training_run_).c_str());
    }
    SameLineIfFits(full_width + gear_width + 8.f);
    if (ui::GhostButton(full_label, true, nullptr, full_size_)) SetFullSize(!full_size_);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(full_size_ ? "Bring back the side panels"
                                     : "Full size: hide the side panels (Asset Browser, Nodes, Properties, Info) "
                                       "while the debugger is shown");
    SameLineIfFits(gear_width);
    if (ui::SecondaryButton(settings_label)) {
        open_options_popup = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Debugger options");
    }

    RenderRunControls(running);
    if (run_mode_ == StudioDebuggerRunMode::FullWorkflow || run_mode_ == StudioDebuggerRunMode::LocalDebug) {
        SameLineIfFits(245.0f, 16.0f);
        RenderSampleStepper();
    }
    RenderCaptureControl();

    ImGui::PopStyleVar();

    if (open_options_popup) {
        ImGui::OpenPopup("StudioDebuggerOptionsPopup");
    }
    ImGui::SetNextWindowSizeConstraints(ImVec2(380.0f, 0.0f), ImVec2(520.0f, FLT_MAX));
    if (ImGui::BeginPopup("StudioDebuggerOptionsPopup")) {
        CardHeading("Debugger options");
        ImGui::Separator();
        ImGui::TextColored(DebuggerFaint(), "DATA");
        ImGui::Checkbox("Rebuild prepared data on the next run", &rebuild_prepared_data_next_run_);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The next run re-prepares the dataset (TF-IDF, encoders, ...)\n"
                              "instead of reusing the cached copy shared with Train.\n"
                              "Applies to one run.");
        }
        ImGui::Separator();
        ImGui::TextColored(DebuggerFaint(), "VIEW");
        ImGui::Checkbox("Show trace timeline", &trace_drawer_open_);
        if (ImGui::Checkbox("Wide inspector", &inspector_expanded_)) {
            inspector_width_ = inspector_expanded_ ? 560.0f : 360.0f;
        }
        int width = static_cast<int>(inspector_width_);
        if (ui::NumberField("##debugWidth", &width, 280, 640, 20, 76.f,
                            "Preferred inspector width in pixels. Narrow windows may limit the actual width.")) {
            inspector_width_ = static_cast<float>(width);
            inspector_expanded_ = width > 440;
            show_inspector_ = true;
        }
        ImGui::SameLine();
        ImGui::TextUnformatted("Inspector width (px)");
        int height = static_cast<int>(trace_drawer_height_);
        if (ui::NumberField("##traceHeight", &height, 145, 4096, 20, 76.f,
                            "Preferred trace height in pixels. The workspace keeps room for the active view.")) {
            trace_drawer_height_ = static_cast<float>(height);
            trace_drawer_open_ = true;
        }
        ImGui::SameLine();
        ImGui::TextUnformatted("Trace height (px)");
        if (ui::SecondaryButton("Reset pane sizes")) {
            inspector_width_ = 360.0f;
            inspector_expanded_ = false;
            trace_drawer_height_ = 220.0f;
            trace_drawer_open_ = false;
        }
        ImGui::Separator();
        RenderTraceSettings();
        ImGui::Separator();
        ImGui::TextColored(DebuggerFaint(), "SESSION");
        if (ui::DangerButton("Clear current session", !running, "Locked while a run is active")) {
            Clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void StudioDebuggerPanel::RenderSessionStatusStrip() {
    if (ViewingCaptureHistory()) {
        ImGui::TextWrapped("Training history    %s",
                           shown_training_run_.c_str());
        SameLineIfFits(155.f);
        if (ui::LinkButton("Return to debug run")) {
            ResetReplay();
            shown_training_run_.clear();
            SelectSection(StudioDebuggerSection::Overview);
            section_view_[0] = 0;
        }
        return;
    }
    if (!shown_training_run_.empty())
        ImGui::TextWrapped("Showing debugger evidence for %s. Return to Replay for the selected training recording.",
                           session_.run_id.empty() ? "the current session" : session_.run_id.c_str());
    auto line = BuildStudioDebuggerStatusLine(
        session_, has_session_, run_in_progress_, running_step_, running_progress_);
    // Historical events from another training run are not the source of local row evidence.
    if (active_section_ == StudioDebuggerSection::Runtime && section_view_[int(active_section_)] == 2 &&
        session_.training_trace_historical && session_.mode != StudioDebuggerRunMode::RuntimeTrace) {
        line.provenance.clear();
    }
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0f, 4.0f));
    // Keep the selector in place when moving from the initial summary to Runs.
    const bool summary = has_session_ && !run_in_progress_ &&
                         active_section_ == StudioDebuggerSection::Overview && section_view_[0] == 0;
    if (!summary) {
        if (has_session_ && session_.run_id != current_run_id_ && !run_in_progress_) {
            ImGui::TextColored(DebuggerMuted(), "Saved session");
            SameLineIfFits(100.f);
        }
        DebuggerStatusPill(line.label.c_str(), line.tone);
        const auto same_line_text = [](const ImVec4& color, const std::string& text) {
            SameLineIfFits(ImGui::CalcTextSize(text.c_str()).x);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2.0f);
            ImGui::PushTextWrapPos(0.f);
            ImGui::TextColored(color, "%s", text.c_str());
            ImGui::PopTextWrapPos();
        };
        same_line_text(DebuggerText(), line.summary);

        if (run_in_progress_) {
            SameLineIfFits(140.f);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 7.0f);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, DebuggerInfo());
            ImGui::ProgressBar(running_progress_, ImVec2(std::min(140.f, ImGui::GetContentRegionAvail().x), 6.0f), "");
            ImGui::PopStyleColor();
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - run_started_).count();
            same_line_text(DebuggerMuted(), FormatSecondsShort(elapsed));
            const char* locked = "Mode, sample and saved runs are locked while a run is active";
            RightAlignOnLine(ImGui::CalcTextSize(locked).x);
            ImGui::TextWrapped("%s", locked);
        } else if (has_session_) {
            const auto& counts = line.counts;
            same_line_text(DebuggerFaint(), "·");
            same_line_text(DebuggerMuted(), std::to_string(counts.traces) + " traces");
            if (counts.errors > 0) {
                same_line_text(DebuggerFaint(), "·");
                same_line_text(DebuggerDanger(), std::to_string(counts.errors) +
                                                     (counts.errors == 1 ? " error" : " errors"));
            }
            if (counts.warnings > 0) {
                same_line_text(DebuggerFaint(), "·");
                same_line_text(DebuggerWarning(), std::to_string(counts.warnings) +
                                                      (counts.warnings == 1 ? " warning" : " warnings"));
            }
            same_line_text(DebuggerFaint(), "·");
            same_line_text(DebuggerMuted(), std::to_string(counts.fixes) +
                                                (counts.fixes == 1 ? " fix" : " fixes"));

            std::string right;
            if (!line.backend.empty()) {
                right = "Ran on " + line.backend;
                if (!line.provenance.empty()) {
                    right += " · " + line.provenance;
                }
            } else {
                right = line.provenance;
            }
            if (!right.empty()) {
                RightAlignOnLine(ImGui::CalcTextSize(right.c_str()).x);
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2.0f);
                ImGui::PushTextWrapPos(0.f);
                ImGui::TextColored(line.backend.empty() ? DebuggerMuted() : DebuggerText(), "%s", right.c_str());
                ImGui::PopTextWrapPos();
            }
        }
    }
    if (!run_status_message_.empty()) {
        ImGui::TextWrapped("%s", run_status_message_.c_str());
    }
    // Back to the canvas, its compile report, and Train after a pass on the
    // graph as it is.
    if (canvas_links_.show_canvas) {
        const auto [headline, passed] =
            canvas_links_.local_debug ? canvas_links_.local_debug() : std::pair<std::string, bool>{};
        // The debugger floats over the canvas: going back hides it (F6 or
        // View > Studio Debugger bring it back with this run).
        if (ui::SecondaryButton(ICON_FA_ARROW_LEFT " Canvas##StudioDebuggerCanvas")) {
            canvas_links_.show_canvas();
            visible_ = false;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Back to the graph on the CyxWiz Studio canvas");
        SameLineIfFits(168.0f);
        if (canvas_links_.show_compile_report && ui::SecondaryButton("Compile report##StudioDebuggerReport"))
            canvas_links_.show_compile_report();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Compile the graph and open its report (F7)");
        if (passed && canvas_links_.train && !run_in_progress_) {
            SameLineIfFits(110.0f);
            if (ui::SecondaryButton(ICON_FA_PLAY " Train##StudioDebuggerTrain", true, nullptr, ui::ButtonSize::Small))
                canvas_links_.train();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Train (F5): Local Debug passed on the graph as it is");
        }
        if (!run_in_progress_ && !headline.empty()) {
            SameLineIfFits(ImGui::CalcTextSize(headline.c_str()).x + 108.f);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2.0f);
            ImGui::PushTextWrapPos(0.f);
            ImGui::TextColored(passed ? DebuggerSuccess() : DebuggerMuted(), "Canvas Local Debug: %s", headline.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    if (rebuild_prepared_data_next_run_ && !run_in_progress_) {
        ImGui::PushTextWrapPos(0.f);
        ImGui::TextColored(DebuggerWarning(), ICON_FA_ROTATE " The next run rebuilds the prepared data (no cache).");
        ImGui::PopTextWrapPos();
    }
    ImGui::PopStyleVar();
}

void StudioDebuggerPanel::RenderStepChecklist(const std::vector<StudioDebuggerStep>& steps) {
    for (const auto& step : steps) {
        ImGui::PushID(step.id.c_str());
        ImGui::BeginGroup();
        ImGui::TextColored(StepColor(step.state), "%s", StepIcon(step.state));
        ImGui::SameLine(0.0f, 6.0f);
        const bool dim = step.state == StudioDebuggerStepState::Pending ||
                         step.state == StudioDebuggerStepState::Skipped ||
                         step.state == StudioDebuggerStepState::Unsupported;
        ImGui::TextColored(dim ? DebuggerMuted() : DebuggerText(), "%s", step.name.c_str());
        ImGui::EndGroup();
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::Text("%s: %s", step.name.c_str(), StudioDebuggerStepStateLabel(step.state));
            if (!step.required) {
                ImGui::TextColored(DebuggerMuted(), "Optional for this mode");
            }
            if (step.seconds > 0.0) {
                ImGui::TextColored(DebuggerMuted(), "%s", FormatSecondsShort(step.seconds).c_str());
            }
            if (!step.detail.empty()) {
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
                ImGui::TextUnformatted(step.detail.c_str());
                ImGui::PopTextWrapPos();
            }
            ImGui::EndTooltip();
        }
        ImGui::PopID();
    }
}

void StudioDebuggerPanel::RenderSectionBar() {
    struct Section {
        const char* label;
        const char* help;
        StudioDebuggerSection id;
    };
    constexpr Section sections[] = {
        {ICON_FA_TABLE_CELLS " Overview", "Workflow, saved runs and comparisons", StudioDebuggerSection::Overview},
        {ICON_FA_DATABASE " Data", "Inspect Train batches from Smoke Run or Data Pipeline Check", StudioDebuggerSection::Data},
        {ICON_FA_CUBES " Model", "Layer capture, construction, shapes and graph path", StudioDebuggerSection::Model},
        {ICON_FA_CHART_LINE " Training", "Gradient health, loss and metrics", StudioDebuggerSection::Training},
        {ICON_FA_CLOCK " Runtime", "Execution, data loading, placement, memory and tensor watches", StudioDebuggerSection::Runtime},
        {ICON_FA_TRIANGLE_EXCLAMATION " Diagnostics", "Studio events and error codes", StudioDebuggerSection::Diagnostics},
        {ICON_FA_PLAY " Replay", "Inspect saved calls and seek captured epochs without changing weights", StudioDebuggerSection::Replay}
    };
    const float width = ImGui::GetContentRegionAvail().x;
    const auto panes = PlanDebuggerPanes(width, inspector_width_, true, true);
    const bool outline = panes.outline ? show_outline_ : compact_pane_ == CompactPane::Outline;
    if (ui::GhostButton(ICON_FA_LIST "##outline", true, nullptr, outline)) {
        if (panes.outline) show_outline_ = !show_outline_;
        else compact_pane_ = outline ? CompactPane::Workspace : CompactPane::Outline;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle the graph outline or recorded layer list");
    for (const auto& entry : sections) {
        SameLineIfFits(ui::ButtonWidth(entry.label, ui::ButtonSize::Small));
        const bool active = active_section_ == entry.id;
        const auto tone = ViewingCaptureHistory() ? view_section_tone_.end() : view_section_tone_.find(entry.id);
        const auto color = tone == view_section_tone_.end() ? DebuggerText() : DebuggerToneColor(tone->second);
        if (ui::GhostButton(entry.label, entry.id != StudioDebuggerSection::Replay || !run_in_progress_,
                            "Wait for this run to finish", active, ui::ButtonSize::Small,
                            active || tone == view_section_tone_.end() ? nullptr : &color))
            SelectSection(entry.id);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.help);
    }
    const char* inspector = ICON_FA_TABLE_COLUMNS "##inspector";
    RightAlignOnLine(ui::ButtonWidth(inspector, ui::ButtonSize::Small));
    const bool inspecting = panes.compact ? compact_pane_ == CompactPane::Inspector : show_inspector_;
    if (ui::GhostButton(inspector, true, nullptr, inspecting)) {
        if (panes.compact) compact_pane_ = inspecting ? CompactPane::Workspace : CompactPane::Inspector;
        else show_inspector_ = !show_inspector_;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle Inspector, Issues and Fixes");
}

void StudioDebuggerPanel::RenderDebuggerOutline() {
    if (active_section_ == StudioDebuggerSection::Overview && section_view_[0] == 0) {
        RenderRunOutline();
        return;
    }
    if (active_section_ == StudioDebuggerSection::Runtime && section_view_[static_cast<int>(active_section_)] == 7) {
        if (ViewingCaptureHistory()) {
            CardHeading("Selected recording");
            ImGui::TextWrapped("%s", shown_training_run_.c_str());
            ImGui::TextWrapped("Rolling capture uses its own saved interval. Choose another run in the recording selector.");
            return;
        }
        ImGui::TextColored(DebuggerBright(), ICON_FA_LIST "  Captured calls");
        const auto view = live_ ? live_->Read() : StudioLiveDebug::View{};
        if (view.calls.empty()) ImGui::TextWrapped("Add a watch and start training to inspect a call.");
        for (int i = 0; i < static_cast<int>(view.calls.size()); ++i) {
            ImGui::PushID(i);
            const auto& c = *view.calls[i];
            const auto label = std::to_string(i+1) + "   " + c.name +
                (c.pin < 0 ? "" : (c.returning ? "  IN " : "  OUT ") + std::to_string(c.pin));
            if (ImGui::Selectable(label.c_str(), i == live_index_)) {
                live_index_ = i;
                rolling_open_ = false;
                compact_pane_ = CompactPane::Workspace;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s\n%s    Call %zu\nInspect without advancing training",
                    studio_pins::Label(live_->Marker().graph, c.node, c.pin, c.returning).c_str(),
                    studio_pins::Kind(c.backward, c.returning), c.invocation);
            ImGui::PopID();
        }
        return;
    }
    if (ViewingCaptureHistory() && active_section_ == StudioDebuggerSection::Runtime &&
        (section_view_[int(active_section_)] == 2 || section_view_[int(active_section_)] == 1)) {
        // This view only needs graph metadata. Do not load a tensor snapshot or
        // fall back to the current debugger graph when a training run is selected.
        ImGui::TextColored(DebuggerBright(), ICON_FA_LIST "  Recorded graph");
        if (!shown_training_read_) {
            ImGui::TextWrapped("Reading training history...");
            return;
        }
        const auto& graph = Recording();
        if (graph.nodes.empty()) ImGui::TextWrapped("No graph was saved with this training run.");
        for (const auto& node : graph.nodes) {
            ImGui::PushID(node.id);
            const auto label = node.name + "  #" + std::to_string(node.id);
            if (ImGui::Selectable(label.c_str(), node.id == recorded_node_)) {
                SelectRecordedGraphNode(node.id);
                SelectSection(StudioDebuggerSection::Model);
                section_view_[int(StudioDebuggerSection::Model)] = 3;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect this node in the recorded graph path");
            ImGui::PopID();
        }
        return;
    }
    ImGui::TextColored(DebuggerBright(), ICON_FA_LIST "  %s", ViewingCaptureHistory() ? "Recorded layers" : "Debug graph");
    const bool recorded = ViewingCaptureHistory();
    if (recorded) {
        RefreshLayerCaptureSource();
        if (layer_capture_) {
            const auto& layers = layer_capture_->Layers();
            for (size_t i = 0; i < layers.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                const auto& layer = layers[i];
                const auto label = std::to_string(i + 1) + "   " + layer.node_name + "  #" + std::to_string(layer.node_id)
                    + (layer.invocation ? "   Call " + std::to_string(layer.invocation + 1) : "");
                if (ImGui::Selectable(label.c_str(), !replay_.missing && i == selected_layer_)) {
                    replay_.playing = false;
                    PickLayer(i);
                    if (active_section_ == StudioDebuggerSection::Runtime &&
                        section_view_[static_cast<int>(active_section_)] == 9) {
                        auto& w = watch_sets_[layer_capture_run_id_];
                        w.selected.clear();
                        for (const auto& tensor : layer.tensors) {
                            if (tensor.role != CapturedTensorRole::Output) continue;
                            const auto key = tensor_watch::Key(layer, tensor);
                            if (!w.pins.contains(key)) continue;
                            w.selected = key;
                            if (key == w.match) break;
                        }
                        w.offset = w.selected == w.match ? w.match_offset : 0;
                    }
                    compact_pane_ = CompactPane::Workspace;
                    if (active_section_ == StudioDebuggerSection::Overview) {
                        SelectSection(StudioDebuggerSection::Model);
                        section_view_[static_cast<int>(active_section_)] = 0;
                    }
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s   %zu recorded tensors", label.c_str(),
                    layer.HasModule() ? "Module" : "Graph operation", layer.tensors.size());
                if (active_section_ == StudioDebuggerSection::Model || active_section_ == StudioDebuggerSection::Training) {
                    RenderRecordedPreview(i);
                    if (const auto* out = layer.Find(CapturedTensorRole::Output)) {
                        std::string shape;
                        for (auto dim : out->tensor.Shape()) shape += (shape.empty() ? "" : " x ") + std::to_string(dim);
                        ImGui::TextDisabled("     %s", shape.empty() ? "Scalar" : shape.c_str());
                    } else ImGui::TextDisabled("     No output saved");
                    ImGui::Spacing();
                }
                ImGui::PopID();
            }
        } else ImGui::TextWrapped("No layers loaded for this snapshot.");
    } else {
        for (const auto& node : view_graph_layout_.nodes) {
            ImGui::PushID(node.id);
            const auto label = node.name + "  #" + std::to_string(node.id);
            if (ImGui::Selectable(label.c_str(), node.id == selected_graph_node_)) {
                SelectGraphNode(node.id);
                replay_.playing = false;
                MatchTraceLayer();
                inspector_pending_ = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Inspect %s in this recording", label.c_str());
            ImGui::PopID();
        }
        if (view_graph_layout_.nodes.empty()) {
            if (has_session_) ImGui::TextWrapped("This session has no recorded graph layout.");
            else ImGui::TextWrapped("Run a check or open a saved run to see its graph.");
        }
    }
    const auto& steps = run_in_progress_ ? running_steps_ : session_.steps;
    if (!steps.empty() && !recorded) {
        ImGui::Spacing();
        ImGui::TextColored(DebuggerFaint(), run_in_progress_ ? "Steps" : "Steps this run");
        RenderStepChecklist(steps);
    }
}

void StudioDebuggerPanel::RenderRunningBoard() {
    ImGui::BeginChild("StudioDebuggerRunningBoard", ImVec2(0.0f, 0.0f), false);
    RenderRunSteps(running_steps_);
    if (BeginCard("StudioDebuggerRunningSteps")) {
        CardHeading(StudioDebuggerRunModeLabel(running_mode_));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(DebuggerMuted(),
                           "Each step stops the run early if it finds a blocking problem.");
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - run_started_).count();
        if (ImGui::BeginTable("StudioDebuggerRunningStepTable", 2,
                              ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings)) {
            ImGui::TableSetupColumn("Step", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Time", ImGuiTableColumnFlags_WidthFixed, 60.0f);
            for (const auto& step : running_steps_) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(StepColor(step.state), "%s", StepIcon(step.state));
                ImGui::SameLine(0.0f, 8.0f);
                const bool pending = step.state == StudioDebuggerStepState::Pending;
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(pending ? DebuggerMuted() : DebuggerText(), "%s",
                                   step.name.c_str());
                if (!step.detail.empty()) {
                    ImGui::SameLine(0.0f, 6.0f);
                    ImGui::TextColored(DebuggerFaint(), "- %s", step.detail.c_str());
                }
                ImGui::PopTextWrapPos();
                ImGui::TableSetColumnIndex(1);
                if (step.state == StudioDebuggerStepState::Running) {
                    ImGui::TextColored(DebuggerInfo(), "running");
                } else if (step.seconds > 0.0) {
                    ImGui::TextColored(DebuggerFaint(), "%s", FormatSecondsShort(step.seconds).c_str());
                }
            }
            ImGui::EndTable();
        }
        ImGui::Spacing();
        ImGui::TextColored(DebuggerMuted(), "Elapsed %s", FormatSecondsShort(elapsed).c_str());
    }
    EndCard();
    ImGui::Spacing();

    const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    const bool side_by_side = half >= 260.0f;
    if (side_by_side) {
        ImGui::BeginChild("StudioDebuggerStopColumn", ImVec2(half, 0.0f),
                          ImGuiChildFlags_AutoResizeY);
    }
    if (BeginCard("StudioDebuggerStopCard")) {
        CardHeading("Stop");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(DebuggerMuted(),
                           "Stops after the current step. Steps already finished keep their "
                           "results, and the run is saved as Stopped so you can inspect it.");
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (ui::DangerButton(stop_requested_ ? "Stopping...##StudioDebuggerStopCard"
                                             : "Stop run##StudioDebuggerStopCard",
                             !stop_requested_, "Stopping after the current step")) {
            RequestStop();
        }
    }
    EndCard();
    if (side_by_side) {
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("StudioDebuggerLiveColumn", ImVec2(0.0f, 0.0f),
                          ImGuiChildFlags_AutoResizeY);
    } else {
        ImGui::Spacing();
    }
    if (BeginCard("StudioDebuggerLiveCard")) {
        CardHeading("Live");
        if (ImGui::BeginTable("StudioDebuggerLiveTable", 2,
                              ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings)) {
            ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 110.0f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
            const auto row = [](const char* key, const std::string& value) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(DebuggerMuted(), "%s", key);
                ImGui::TableSetColumnIndex(1);
                ImGui::TextUnformatted(value.c_str());
            };
            row("Mode", StudioDebuggerRunModeLabel(running_mode_));
            row("Current step", running_step_.empty() ? std::string("Preparing") : running_step_);
            row("Sample", std::to_string(selected_sample_index_));
            char progress[16];
            std::snprintf(progress, sizeof(progress), "%d%%",
                          static_cast<int>(running_progress_ * 100.0f + 0.5f));
            row("Progress", progress);
            ImGui::EndTable();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(DebuggerFaint(),
                           "Traces appear in the drawer and on the graph when the run finishes.");
        ImGui::PopTextWrapPos();
    }
    EndCard();
    if (side_by_side) {
        ImGui::EndChild();
    }
    ImGui::EndChild();
}

void StudioDebuggerPanel::RenderActiveWorkspace() {
    int& view = section_view_[static_cast<int>(active_section_)];
    const auto selector = [&view](const char* id, const char* const* labels, int count) {
        view = std::clamp(view, 0, count - 1);
        SubViewSelector(id, labels, count, &view);
        if (count > 1) {
            ImGui::Spacing();
        }
    };
    switch (active_section_) {
        case StudioDebuggerSection::Overview: {
            static const char* const kViews[] = {"Summary", "Runs", "Compare"};
            const int previous = view;
            selector("StudioDebuggerOverviewViews", kViews, 3);
            if (previous == 0 && view != 0) EnsureHistory();
            active_lens_ = StudioDebuggerLens::Overview;
            if (view != 0 && !selection_error_.empty()) ImGui::TextWrapped("%s", selection_error_.c_str());
            if (view == 0) {
                ImGui::BeginChild("StudioDebuggerOverviewSummary", ImVec2(0.0f, 0.0f), false);
                RenderOverview();
                ImGui::EndChild();
            } else if (view == 1) {
                RenderRunHistory();
            } else {
                RenderRunComparison();
            }
            return;
        }
        case StudioDebuggerSection::Data:
            active_lens_ = StudioDebuggerLens::Preprocessing;
            RenderBatchInspector();
            return;
        case StudioDebuggerSection::Model: {
            static const char* const kViews[] = {"Layers", "Construction", "Shape comparison", "Graph path", "Recorded tensor"};
            selector("StudioDebuggerModelViews", kViews, shown_training_run_.empty() && !layer_capture_ ? 4 : 5);
            active_lens_ = StudioDebuggerLens::Shapes;
            if (view == studio_optimizer::kRecordedTensorView) {
                if (ui::SecondaryButton("Back to layers")) view = 0;
                SameLineIfFits(160.f);
                if (ui::SecondaryButton("Back to gradients")) {
                    SelectSection(StudioDebuggerSection::Training);
                    section_view_[static_cast<int>(active_section_)] = 1;
                }
                if (shown_training_run_.empty()) ImGui::TextWrapped("Local Debug capture");
            else ImGui::TextWrapped("Saved evaluation at epoch %d", replay_.epoch);
                if (layer_capture_ && layer_capture_labels_.size() > 1) RenderSnapshotComparison();
                RenderReplay(true);
            } else if (view == 0) {
                RenderLayersView();
            } else if (view == 1) {
                if (!shown_training_run_.empty()) ImGui::TextDisabled("Local debug trace");
                RenderModelConstructionTrace();
            } else if (view == 2) {
                if (!shown_training_run_.empty()) ImGui::TextDisabled("Local debug trace");
                RenderShapeProphecyTrace();
            } else if (!shown_training_run_.empty()) {
                RenderSavedPath();
            } else {
                RenderGraphTraceView();
            }
            return;
        }
        case StudioDebuggerSection::Training: {
            static const char* const kViews[] = {"Loss & metrics", "Gradients", "Local debug"};
            selector("StudioDebuggerTrainingViews", kViews, 3);
            if (view != 2) {
                if (!shown_training_run_.empty()) RenderTrainingHistory(view == 1);
                else {
                    ImGui::TextWrapped("Choose a saved training run to see epoch metrics and recorded gradients.");
                    if (ui::SecondaryButton("Saved runs")) { SelectSection(StudioDebuggerSection::Overview); section_view_[0] = 1; }
                    SameLineIfFits(150.f);
                    if (ui::SecondaryButton("Local debug")) view = 2;
                }
                return;
            }
            ImGui::TextWrapped("Local debug   %s", session_.run_id.empty() ? "No trace selected" : session_.run_id.c_str());
            static const char* const local[] = {"Gradient health", "Loss and metrics"};
            SubViewSelector("LocalTrainingViews", local, 2, &local_training_view_);
            if (local_training_view_ == 0) {
                active_lens_ = StudioDebuggerLens::Gradients;
                RenderGradientHealth();
            } else {
                active_lens_ = StudioDebuggerLens::Values;
                RenderLossMetricExplainer();
            }
            return;
        }
        case StudioDebuggerSection::Runtime: {
            static const char* const kViews[] = {"Execution", "Timeline", "Data preparation",
                                                 "Backend", "Tensors", "Memory", "Crash", "Breakpoints",
                                                 "Data Loader", "Watches"};
            // Preserve existing view IDs while keeping loader activity beside Timeline.
            constexpr int order[] = {0,1,8,2,3,4,5,6,7,9};
            constexpr const char* tips[] = {
                "Inspect training status and reported stages", "Filter events and zoom into a thread",
                "Follow a recorded row through its split, missing values and normalization. Inspect preparation time and memory.", "Compare measured operations with compiler decisions",
                "Inspect tensor origins and consumers", "Compare allocated and locked memory",
                "Inspect the last run and its recovery evidence", "Pause training on a matching call",
                "Inspect conversion threads and the prefetch queue", "Pin and compare captured outputs"
            };
            if (ImGui::GetContentRegionAvail().x < 460.f) {
                selector("StudioDebuggerRuntimeViews", kViews, 10);
            } else {
                ImGui::PushID("runtimeViews");
                for (int i : order) {
                    if (i) SameLineIfFits(ui::ButtonWidth(kViews[i],ui::ButtonSize::Small));
                    if (ui::GhostButton(kViews[i],true,nullptr,view==i,ui::ButtonSize::Small)) view=i;
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",tips[i]);
                }
                ImGui::PopID();
                ImGui::Separator();
            }
            active_lens_ = StudioDebuggerLens::Runtime;
            RefreshLiveTrainingTrace();
            const auto source = session_.run_id + "/" + session_.training_trace.run_id;
            if (runtime_source_ != source) {
                runtime_source_ = source;
                selected_runtime_event_key_.clear();
                loader_key_.clear();
                event_filter_[0] = 0;
                event_batch_ = 0;
                timed_only_ = false;
                timeline_zoom_.reset();
            }
            switch (view) {
                case 0: RenderTrainingTrace(); break;
                case 1:
                    {
                        static const char* const pages[] = {"Events", "Find stalls", "Capture cost", "Startup"};
                        SubViewSelector("TimelinePages", pages, 4, &timeline_page_);
                    }
                    if (timeline_page_ != 0) {
                        RenderStalls(false);
                        break;
                    }
                    ImGui::BeginChild("StudioDebuggerRuntimeTimelineView", ImVec2(0.0f, 0.0f), false);
                    RenderEventPicker();
                    RenderRuntimeTimeline(session_.training_trace);
                    ImGui::Spacing();
                    RenderEventList();
                    RenderLayerTimingBreakdown(session_.training_trace);
                    ImGui::EndChild();
                    break;
                case 2: RenderPreparation(false); break;
                case 3: RenderBackendDecisionAudit(); break;
                case 4: RenderTensorLifecycle(); break;
                case 5: RenderMemoryTrace(session_.training_trace); break;
                case 7: RenderBreakpoints(); break;
                case 8: RenderLoader(); break;
                case 9: RenderWatches(); break;
                default: RenderLastRun(); break;
            }
            return;
        }
        case StudioDebuggerSection::Replay:
            active_lens_ = StudioDebuggerLens::Overview;
            RenderReplay(false);
            return;
        case StudioDebuggerSection::Diagnostics:
            active_lens_ = StudioDebuggerLens::StudioEvents;
            {
                static const char* const views[] = {"Error codes", "Studio events"};
                selector("StudioDiagnostics", views, 2);
                RenderDiagnostics();
            }
            return;
    }
}

void StudioDebuggerPanel::RenderCanvasFindings(int node_id, uint64_t graph_hash) const {
    // Read only. Never change the run, workflow filter or timeline in the full debugger.
    if (!has_session_ || session_.graph_hash != graph_hash || !CanFocusRecorded(node_id)) {
        ImGui::TextWrapped(has_session_ ? "The current run belongs to a different graph revision."
                                       : "No trace for this node. Collect a run in Studio Debugger to inspect runtime values.");
        return;
    }
    int seen = 0;
    for (const auto& trace : session_.traces) {
        if (trace.node_id != node_id) continue;
        if (((trace.phase == "FillMissing" || trace.phase == "Normalize") && trace.payload.contains("message")) ||
            (trace.phase == "DataSplit" && trace.payload.contains("selected_part")) ||
            (trace.phase == "SQLQuery" && trace.payload.contains("output_rows"))) {
            ImGui::TextWrapped("%s", trace.payload.value("message", "").c_str());
            ++seen;
            continue;
        }
        if (++seen <= 3)
            ImGui::TextWrapped("%s  %s", trace.phase.c_str(), TraceStatusLabel(trace.status).c_str());
    }
    if (seen > 3) ImGui::TextWrapped("%d more records in Studio Debugger", seen - 3);
    if (!seen) ImGui::TextWrapped("This run has no trace for node #%d.", node_id);
    for (const auto& issue : session_.issues)
        if (issue.node_id == node_id) ImGui::TextWrapped("%s", issue.message.c_str());
    for (const auto& fix : session_.recommendations)
        if (fix.node_id == node_id) ImGui::TextWrapped("%s", fix.title.c_str());
}

void StudioDebuggerPanel::RenderInspectorHeader() {
    std::string title = canvas_node_title_.empty() ? "Nothing selected" : canvas_node_title_;
    std::string status;
    int node_id = -1;
    if (selected_trace_index_ >= 0 &&
        selected_trace_index_ < static_cast<int>(session_.traces.size())) {
        const auto& trace = session_.traces[selected_trace_index_];
        title = trace.node_name.empty() ? trace.phase : trace.node_name;
        status = trace.status;
        node_id = trace.node_id;
    } else if (selected_graph_node_ >= 0) {
        node_id = selected_graph_node_;
        title = "Node " + std::to_string(node_id);
        for (const auto& box : view_graph_layout_.nodes) {
            if (box.id == node_id) {
                title = box.name;
                break;
            }
        }
        if (const auto it = view_node_status_.find(node_id); it != view_node_status_.end()) {
            status = it->second.worst_status;
        }
    }
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerBright());
    ImGui::TextWrapped("%s", FollowingCanvas() && !canvas_node_title_.empty() ? canvas_node_title_.c_str() : title.c_str());
    ImGui::PopStyleColor();
    if (!status.empty()) {
        SameLineIfFits(ImGui::CalcTextSize(TraceStatusLabel(status).c_str()).x + 30.f);
        DebuggerStatusPill(TraceStatusLabel(status).c_str(), TraceStatusTone(status));
    }
    if (node_id >= 0 && focus_node_callback_ && !parked_latest_ && session_.run_id == current_run_id_) {
        const char* label = ICON_FA_CROSSHAIRS " Show on canvas";
        RightAlignOnLine(ui::ButtonWidth(label, ui::ButtonSize::Small));
        if (ui::SecondaryButton(label, CanFocusRecorded(node_id), "Requires a matching recorded graph and project")) {
            focus_node_callback_(node_id);
        }
    }
    ImGui::Separator();
}

void StudioDebuggerPanel::RenderInspectorPane() {
    const int evidence_view = section_view_[static_cast<int>(active_section_)];
    if (active_section_ == StudioDebuggerSection::Runtime && evidence_view == 1 && timeline_page_ != 0) {
        RenderStalls(true);
        return;
    }
    if (active_section_ == StudioDebuggerSection::Runtime && evidence_view == 2) {
        RenderPreparation(true);
        return;
    }
    if (active_section_ == StudioDebuggerSection::Diagnostics ||
        (active_section_ == StudioDebuggerSection::Runtime &&
        (evidence_view == 0 || evidence_view == 1 || evidence_view == 5 || evidence_view >= 8))) {
        RenderEvidenceInspector();
        return;
    }
    if (active_section_ == StudioDebuggerSection::Runtime && section_view_[static_cast<int>(active_section_)] == 7) {
        if (ViewingCaptureHistory()) {
            CardHeading("Recorded interval");
            ImGui::TextWrapped("Use the chart to inspect one batch. Only the first match can contain tensor values. Later batches require an explicit follow-up during training.");
            return;
        }
        ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Breakpoint inspector");
        const auto view = live_ ? live_->Read() : StudioLiveDebug::View{};
        const auto& marker = live_ ? live_->Marker() : marker_;
        if (!marker.watches.empty()) {
            if (!marker_.watches.empty() && !MarkerMatchesCanvas())
                ImGui::TextWrapped("Watches disarmed for the edited graph.");
            ImGui::TextWrapped("Watch graph revision %llu", static_cast<unsigned long long>(marker.graph.revision));
            for (const auto& w : marker.watches) {
                const char* rule = !w.rule.enabled ? "Muted" : w.rule.condition == 2 ? "NaN or infinity" :
                                   w.rule.condition == 1 ? "Maximum exceeds" : w.returning ? "Gradient returns" :
                                   w.backward ? "Gradient arrives" : "Call completes";
                ImGui::TextWrapped("%s", studio_pins::Title(marker.graph, w).c_str());
                if (w.call) ImGui::TextDisabled("Call %d", w.call);
                if (w.rule.enabled && w.rule.condition == 1)
                    ImGui::TextDisabled("%s %.8g", rule, w.rule.threshold);
                else ImGui::TextDisabled("%s", rule);
            }
            ImGui::Spacing();
        }
        if (view.calls.empty()) {
            ImGui::TextWrapped("Each watch has its own condition. Watch forward outputs, incoming gradients or input returns before addition. "
                               "Step next follows the paused pass. Previous recorded reviews history without rewinding training.");
            ImGui::TextWrapped("Continue releases this marker for the rest of the run.");
            return;
        }
        const int index = live_sequence_ == view.sequence ? live_index_ : static_cast<int>(view.calls.size())-1;
        if (index < 0 || index >= static_cast<int>(view.calls.size())) return;
        const auto& call = *view.calls[index];
        ImGui::TextWrapped("%s", view.run.c_str());
        if (view.paused) ImGui::TextColored(view.calls.back()->match >= 0 && view.calls.back()->rule.Breach() ?
            DebuggerDanger() : DebuggerInfo(), "Worker paused at #%d", view.calls.back()->node);
        ImGui::TextWrapped("%s", studio_pins::Label(marker.graph, call.node, call.pin, call.returning).c_str());
        if (call.module == kGraphWatch) ImGui::TextDisabled("Graph operation");
        else ImGui::TextDisabled("Module %zu", call.module);
        if (call.mapped) ImGui::TextWrapped("Sequential boundary mapped from module provenance.");
        if (call.source >= 0) {
            ImGui::TextWrapped("Returns to %s", studio_pins::Label(marker.graph, call.source, call.source_pin, false).c_str());
            if (call.source_call) ImGui::TextWrapped("Producer call %zu", call.source_call);
        }
        ImGui::TextWrapped("Epoch %d    %s %d", call.epoch, view.message.find("Evaluation") == 0 ? "Update" : "Batch", call.batch);
        const auto describe = [&](const LiveValues& v, bool output) {
            std::string shape;
            for (auto d : v.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
            ImGui::Separator();
            ImGui::TextWrapped("%s   %s", call.returning ? "Returned dL/dX" : call.backward ? "Incoming dL/dY" : output ? "Output" : "First input", shape.c_str());
            const auto offset = static_cast<size_t>(live_offsets_[{index, output}]);
            if (offset < v.data.size()) ImGui::TextWrapped("Offset %zu    %.9g", offset, v.data[offset]);
            else if (output && call.match >= 0 && !call.match_page.empty() && offset / 64 == size_t(call.match) / 64)
                ImGui::TextWrapped("Offset %zu    %.9g", offset, call.match_page[offset % 64]);
            else if (view.paused && size_t(index+1) == view.calls.size()) {
                const auto page = live_->ReadPage(output);
                if (page && page->sequence == view.sequence && offset >= page->start && offset-page->start < page->data.size())
                    ImGui::TextWrapped("Offset %zu    %.9g", offset, page->data[offset-page->start]);
            }
            ImGui::TextWrapped("%zu preview values retained", v.data.size() + (output ? call.match_page.size() : 0));
        };
        if (!call.input.shape.empty()) describe(call.input, false);
        describe(call.output, true);
        ImGui::Separator();
        ImGui::TextWrapped("Green cells are positive and blue cells are negative. Red marks a breach or a nonfinite value. The outline marks the selection.");
        return;
    }
    if (ViewingCaptureHistory()) {
        inspector_pending_ = false;
        ImGui::TextColored(DebuggerBright(), ICON_FA_BUG "  Inspector");
        if (active_section_ == StudioDebuggerSection::Model &&
            section_view_[static_cast<int>(active_section_)] == studio_optimizer::kRecordedTensorView) {
            ImGui::TextWrapped("Saved run");
            ImGui::TextWrapped("%s", shown_training_run_.c_str());
            ImGui::TextWrapped("Epoch %d", replay_.epoch);
            if (ui::SecondaryButton("Return to replay")) SelectSection(StudioDebuggerSection::Replay);
            return;
        }
        if (active_section_ == StudioDebuggerSection::Model && evidence_view == 3 && replay_.missing) {
            if (const auto* node = Recording().Find(recorded_node_))
                ImGui::TextWrapped("%s  #%d", node->name.c_str(), node->id);
            ImGui::TextWrapped("%s", layer_capture_loading_ ? "Reading the saved snapshot..." :
                               "Graph links only. No layer record for this node in the selected snapshot.");
            return;
        }
        if (active_section_ == StudioDebuggerSection::Model && RenderLayersInspector()) return;
        if (active_section_ == StudioDebuggerSection::Overview) {
            RenderRunInspector();
            if (ui::SecondaryButton("Open replay")) SelectSection(StudioDebuggerSection::Replay);
        } else if (active_section_ == StudioDebuggerSection::Training &&
                   section_view_[static_cast<int>(active_section_)] == 0) {
            ImGui::TextWrapped("Epoch %d", replay_.epoch);
            ImGui::TextWrapped("%s", layer_capture_ ? "Saved evaluation available" : "Metrics only");
            if (ui::SecondaryButton("Open replay")) SelectSection(StudioDebuggerSection::Replay);
            if (ui::SecondaryButton("Inspect gradients", bool(layer_capture_))) section_view_[static_cast<int>(active_section_)] = 1;
        } else RenderReplay(true);
        return;
    }
    if (!ImGui::BeginTabBar("StudioDebuggerInspectorTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        return;
    }
    if (ImGui::BeginTabItem("Inspector", nullptr, inspector_pending_ ? ImGuiTabItemFlags_SetSelected
                                                                     : ImGuiTabItemFlags_None)) {
        inspector_pending_ = false;
        const bool layers_view = active_section_ == StudioDebuggerSection::Model &&
                                 section_view_[static_cast<int>(StudioDebuggerSection::Model)] == 0;
        if (active_section_ == StudioDebuggerSection::Replay && !run_in_progress_) {
            RenderReplay(true);
            ImGui::EndTabItem();
        } else if (active_section_ == StudioDebuggerSection::Overview && section_view_[0] == 0 &&
                   !run_in_progress_ && RenderRunInspectorDetails()) {
            ImGui::EndTabItem();
        } else if (layers_view && RenderLayersInspector()) {
            ImGui::EndTabItem();
        } else {
            if (active_section_ == StudioDebuggerSection::Overview && section_view_[0] != 0) RenderRunInspector();
            if (active_section_ != StudioDebuggerSection::Overview || section_view_[0] == 0 ||
                selected_graph_node_ >= 0 || selected_trace_index_ >= 0 || !canvas_node_title_.empty())
                RenderInspectorHeader();
            const bool has_trace = selected_trace_index_ >= 0 &&
                selected_trace_index_ < static_cast<int>(session_.traces.size());
            if (!has_trace && selected_graph_node_ < 0 && !canvas_node_title_.empty()) {
                ImGui::TextWrapped("No matching trace for this node. Run preflight to collect findings.");
            } else if (!has_trace && selected_graph_node_ >= 0) {
                ImGui::BeginChild("StudioDebuggerNodeFindings", ImVec2(0.0f, 0.0f), false);
                ImGui::PushTextWrapPos(0.0f);
                bool any = false;
                for (const auto& issue : session_.issues) {
                    if (issue.node_id != selected_graph_node_) continue;
                    any = true;
                    const DebuggerTone tone = issue.level == IssueLevel::Error ? DebuggerTone::Danger
                        : issue.level == IssueLevel::Warning ? DebuggerTone::Warning
                                                             : DebuggerTone::Info;
                    ImGui::TextColored(DebuggerToneColor(tone), ICON_FA_CIRCLE);
                    ImGui::SameLine(0.0f, 6.0f);
                    ImGui::TextUnformatted(issue.message.c_str());
                    if (!issue.error_code.empty()) {
                        ImGui::TextColored(DebuggerFaint(), "%s", issue.error_code.c_str());
                    }
                    ImGui::Spacing();
                }
                for (const auto& rec : session_.recommendations) {
                    if (rec.node_id != selected_graph_node_) continue;
                    any = true;
                    ImGui::TextColored(DebuggerAccentText(), "Fix: %s", rec.title.c_str());
                    if (!rec.action.empty()) {
                        ImGui::TextColored(DebuggerMuted(), "%s", rec.action.c_str());
                    }
                    ImGui::Spacing();
                }
                if (!any) {
                    ImGui::TextColored(DebuggerMuted(), "No traces or findings for this node in this run.");
                }
                ImGui::PopTextWrapPos();
                ImGui::EndChild();
            } else if (has_session_ || active_section_ != StudioDebuggerSection::Overview || section_view_[0] == 0) {
                RenderSelectedTraceDetails();
            }
            ImGui::EndTabItem();
        }
    }
    const std::string issues = "Issues (" + std::to_string(session_.issues.size()) + ")###Issues";
    if (ImGui::BeginTabItem(issues.c_str())) {
        RenderIssueList();
        ImGui::EndTabItem();
    }
    const std::string fixes = "Fixes (" + std::to_string(CountStudioDebuggerFixes(session_)) + ")###Fixes";
    if (ImGui::BeginTabItem(fixes.c_str())) {
        RenderRecommendations();
        ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
}

void StudioDebuggerPanel::RenderWorkbenchBody() {
    if (active_section_ == StudioDebuggerSection::Overview && section_view_[0] != 0) EnsureHistory();
    const bool tensors = active_section_ == StudioDebuggerSection::Replay ||
        active_section_ == StudioDebuggerSection::Model || active_section_ == StudioDebuggerSection::Training ||
        (active_section_ == StudioDebuggerSection::Runtime && section_view_[static_cast<int>(active_section_)] == 9);
    const StudioCaptureDevice capture_device(tensors);
    if (!capture_device.Ready()) {
        ImGui::TextWrapped("The selected compute device is unavailable. Check the device in Preferences.");
        return;
    }
    ImVec2 available_size = ImGui::GetContentRegionAvail();
    // Let the parent scroll the toolbar away on short detached windows.
    available_size.y = std::max(available_size.y, 16.f * ImGui::GetTextLineHeightWithSpacing());
    const auto panes = PlanDebuggerPanes(available_size.x, inspector_width_, show_outline_, show_inspector_);
    inspector_beside_workspace_ = panes.inspector > 0;
    if (panes.compact && inspector_pending_) compact_pane_ = CompactPane::Inspector;
    if ((!panes.compact && compact_pane_ == CompactPane::Inspector) || panes.outline > 0)
        compact_pane_ = CompactPane::Workspace;
    if (panes.outline > 0) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 10.0f));
        ImGui::BeginChild("StudioDebuggerOutline", ImVec2(panes.outline, available_size.y),
                          ImGuiChildFlags_AlwaysUseWindowPadding);
        RenderDebuggerOutline();
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::SameLine(0.0f, 0.0f);
    }

    const auto workspace = [this]() {
        if (run_in_progress_) {
            RenderRunningBoard();
        } else {
            RenderActiveWorkspace();
        }
    };

    const float content_width = available_size.x - panes.outline;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 10.0f));
    if (!panes.inspector || compact_pane_ == CompactPane::Outline) {
        ImGui::PushID(static_cast<int>(compact_pane_));
        ImGui::BeginChild("StudioDebuggerCompactBody", ImVec2(0.0f, available_size.y),
                          ImGuiChildFlags_AlwaysUseWindowPadding);
        if (compact_pane_ != CompactPane::Workspace &&
            ui::SecondaryButton(ICON_FA_CHEVRON_LEFT " Workspace")) {
            compact_pane_ = CompactPane::Workspace;
            inspector_pending_ = false;
        }
        if (compact_pane_ == CompactPane::Outline) RenderDebuggerOutline();
        else if (compact_pane_ == CompactPane::Inspector) RenderInspectorPane();
        else workspace();
        ImGui::EndChild();
        ImGui::PopID();
        ImGui::PopStyleVar();
        return;
    }

    constexpr float splitter_width = 10.0f;
    const float workspace_width = content_width - panes.inspector - splitter_width;

    ImGui::BeginChild("StudioDebuggerPrimaryWorkspace", ImVec2(workspace_width, available_size.y),
                      ImGuiChildFlags_AlwaysUseWindowPadding);
    workspace();
    ImGui::EndChild();

    ImGui::SameLine(0.0f, 0.0f);
    const float change = PaneGrip("##StudioDebuggerInspectorSplitter", ImVec2(splitter_width, available_size.y), true);
    if (change != 0.f) {
        inspector_width_ = PlanDebuggerPanes(available_size.x, panes.inspector + change, show_outline_, true).inspector;
        inspector_expanded_ = inspector_width_ > 440.0f;
    }

    ImGui::SameLine(0.0f, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, DebuggerPanelBg());
    ImGui::BeginChild("StudioDebuggerInspectorPane", ImVec2(panes.inspector, available_size.y),
                      ImGuiChildFlags_AlwaysUseWindowPadding);
    RenderInspectorPane();
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
}

void StudioDebuggerPanel::RenderTraceDrawer(float height) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 6.0f));
    ImGui::BeginChild("StudioDebuggerTraceDrawer", ImVec2(0.0f, height),
                      ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const std::string toggle = std::string(trace_drawer_open_ ? ICON_FA_CHEVRON_DOWN
                                                              : ICON_FA_CHEVRON_RIGHT) +
        " Trace timeline##StudioDebuggerTraceDrawerToggle";
    if (ui::LinkButton(toggle.c_str())) {
        trace_drawer_open_ = !trace_drawer_open_;
    }
    ImGui::SameLine();
    ImGui::TextColored(DebuggerFaint(), "%s · %zu records", ActiveLensName(),
                       session_.traces.size());
    if (trace_drawer_open_ && height > 60.0f) {
        ImGui::Spacing();
        RenderTraceTimeline();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

void StudioDebuggerPanel::RenderLensContent() {
    if (ViewingCaptureHistory()) {
        RenderWorkbenchBody();
        return;
    }
    const float total_height = std::max(0.f, ImGui::GetContentRegionAvail().y - 2.f * ImGui::GetStyle().ItemSpacing.y);
    const float collapsed_height = 32.0f;
    const float minimum_body_height = 150.0f;
    float drawer_height = trace_drawer_open_
        ? std::clamp(trace_drawer_height_, 145.0f, std::max(145.0f, total_height * 0.55f))
        : collapsed_height;
    if (total_height - drawer_height < minimum_body_height) {
        drawer_height = std::max(collapsed_height, total_height - minimum_body_height);
    }

    const float splitter_height = trace_drawer_open_ ? 9.0f : 0.0f;
    const float body_height = std::max(16.f * ImGui::GetTextLineHeightWithSpacing(),
                                       total_height - drawer_height - splitter_height);
    ImGui::BeginChild("StudioDebuggerWorkbenchBody", ImVec2(0.0f, body_height), false,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    RenderWorkbenchBody();
    ImGui::EndChild();

    if (trace_drawer_open_) {
        const float change = PaneGrip("##StudioDebuggerTraceDrawerSplitter",
                                      ImVec2(ImGui::GetContentRegionAvail().x, splitter_height), false);
        if (change != 0.f)
            trace_drawer_height_ = std::clamp(drawer_height + change, 145.f, std::max(145.f, total_height * .55f));
    }
    RenderTraceDrawer(drawer_height);
}

void StudioDebuggerPanel::SetFullSize(bool on) {
    if (full_size_ == on) return;
    full_size_ = on;
    if (full_size_callback_) full_size_callback_(on);
}

void StudioDebuggerPanel::Render() {
    if (!visible_) {
        if (live_ && live_->Armed()) live_->Release(false);
        replay_.controlled.reset();
        replay_.gradient.reset();
        replay_.paired.reset();
        replay_.playing = false;
        SetFullSize(false);
        return;
    }

    PollRunProgress();
    RebuildViewModelIfNeeded();
    ImGui::SetNextWindowSize(ImVec2(1280.0f, 820.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(380.0f, 420.0f), ImVec2(FLT_MAX, FLT_MAX));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
    const std::string title = std::string(ICON_FA_BUG) + " Studio Debugger###StudioDebuggerPanel";
    ::gui::NextWindowMayLeave(title.c_str());
    const bool shown = ImGui::Begin(title.c_str(), &visible_);
    ::gui::TabMenu(title.c_str(), &visible_);
    if (shown) {
        RefreshLiveTrainingTrace();
        // A whole training run can finish behind another tab. Drain its
        // publications once when idle, before any history reader draws.
        if (!history_refresh_in_progress_ &&
            (!history_loaded_ || history_store_revision_ != SavedRunRevision::Current() ||
             (ImGui::IsWindowAppearing() && history_scope_ != RunScope())) &&
            !RecordingBusy()) {
            RequestRunHistoryRefresh();
        }
        RenderToolbar();
        RenderSessionStatusStrip();
        RenderLiveStatus();
        RenderSectionBar();
        RenderLensContent();
    }
    ImGui::End();
    // Full size lasts while the debugger's tab is the one shown.
    if (!visible_) {
        replay_.controlled.reset();
        replay_.gradient.reset();
        replay_.paired.reset();
    }
    if (!shown || !visible_) { replay_.playing = false; SetFullSize(false); }
    ImGui::PopStyleVar();
}

} // namespace cyxwiz
