// job_monitor_panel.cpp - Active jobs monitoring with daemon integration
#include "gui/panels/job_monitor_panel.h"
#include "gui/icons.h"
#include <imgui.h>
#include <implot.h>
#include <spdlog/spdlog.h>
#include <chrono>
#include <cmath>
#include <ctime>

namespace cyxwiz::servernode::gui {

void JobMonitorPanel::Render() {
    ImGui::PushFont(GetSafeFont(FONT_LARGE));
    ImGui::Text("%s Job Monitor", ICON_FA_BARS_PROGRESS);
    ImGui::PopFont();
    ImGui::Separator();

    // Connection status
    if (IsDaemonConnected()) {
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f), "%s Daemon Connected", ICON_FA_LINK);
    } else {
        ImGui::TextColored(ImVec4(0.8f, 0.3f, 0.3f, 1.0f), "%s Daemon Disconnected", ICON_FA_LINK_SLASH);
        ImGui::TextDisabled("Connect to daemon to monitor jobs.");
        return;
    }

    ImGui::Spacing();

    // Controls
    if (ImGui::Button(ICON_FA_ROTATE " Refresh")) {
        RefreshJobs();
    }

    ImGui::SameLine();
    ImGui::Checkbox("Show Completed", &show_completed_);
    ImGui::SameLine();
    ImGui::Checkbox("Show Failed", &show_failed_);

    ImGui::Spacing();

    // Load jobs if not loaded
    if (!jobs_loaded_) {
        RefreshJobs();
        jobs_loaded_ = true;
    }

    // Count active jobs
    int active_count = 0;
    int pending_count = 0;
    for (const auto& job : jobs_) {
        if (core::Runs(job.phase)) active_count++;
        else if (!core::HasEnded(job.phase)) pending_count++;
    }

    ImGui::TextDisabled("%d active, %d pending jobs", active_count, pending_count);
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    if (jobs_.empty()) {
        ImGui::TextDisabled("No jobs to display.");
        ImGui::Text("Jobs will appear here when submitted to this node.");
        return;
    }

    // Render job cards
    for (const auto& job : jobs_) {
        // Filter based on status
        if (job.phase == core::JobPhase::Finished ? !show_completed_ : core::HasEnded(job.phase) && !show_failed_) continue;

        RenderJobCard(job);
    }

    // Dialogs
    RenderCancelDialog();
}

void JobMonitorPanel::RenderJobCard(const core::NodeJob& job) {
    // A job sent again after it ended has two cards
    ImGui::PushID((job.id + std::to_string(job.received_at) + std::to_string(job.ended_at)).c_str());

    // Create a visual card
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f);
    ImGui::BeginChild("JobCard", ImVec2(-1, 180), true);

    // Header: Job ID and Status
    ImGui::Text("%s %s", ICON_FA_CUBE, job.name.empty() ? job.id.c_str() : job.name.c_str());
    ImGui::SameLine(ImGui::GetContentRegionAvail().x - 80);
    ImGui::TextColored(GetStatusColor(job.phase), "%s", core::JobPhaseName(job.phase));

    ImGui::TextDisabled("ID: %s", job.id.c_str());
    ImGui::Spacing();

    // Progress section
    if (core::Runs(job.phase)) {
        ImGui::Text("Epoch %d / %d", job.last.epoch, job.epochs);
        ImGui::ProgressBar(static_cast<float>(job.progress), ImVec2(-1, 18));
    }
    if (!job.reason.empty()) ImGui::TextWrapped("%s", job.reason.c_str());

    // Metrics
    ImGui::Columns(2, nullptr, false);

    ImGui::Text("Loss");
    if (std::isfinite(job.last.loss)) ImGui::TextColored(ImVec4(0.8f, 0.6f, 0.3f, 1.0f), "%.6f", job.last.loss);
    else ImGui::TextDisabled("-");
    ImGui::NextColumn();

    ImGui::Text("Accuracy");
    if (std::isfinite(job.last.accuracy)) ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f), "%.2f%%", job.last.accuracy * 100);
    else ImGui::TextDisabled("-");
    ImGui::Columns(1);

    if (!job.losses.empty()) {
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0, 0));
        if (ImPlot::BeginPlot("##LossSparkline", ImVec2(-1, 40), ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                             ImPlotFlags_NoMouseText | ImPlotFlags_NoInputs | ImPlotFlags_NoMenus)) {
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations);
            ImPlot::SetNextLineStyle(ImVec4(0.8f, 0.6f, 0.3f, 1.0f));
            ImPlot::PlotLine("Loss", job.losses.data(), static_cast<int>(job.losses.size()), job.losses_step, job.losses_from);
            ImPlot::EndPlot();
        }
        ImPlot::PopStyleVar();
    }

    ImGui::Spacing();

    // Action buttons (only for active jobs)
    if (!core::HasEnded(job.phase)) {
        if (ImGui::Button(ICON_FA_STOP " Cancel")) {
            pending_cancel_id_ = job.id;
            pending_cancel_name_ = job.name.empty() ? job.id : job.name;
            cancel_error_.clear();
            show_cancel_dialog_ = true;
        }
    }

    if (job.started_at > 0 && (job.ended_at > 0 || !core::HasEnded(job.phase))) {
        const auto now = job.ended_at ? std::chrono::system_clock::from_time_t(job.ended_at) : std::chrono::system_clock::now();
        auto started = std::chrono::system_clock::from_time_t(job.started_at);
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - started).count();
        ImGui::SameLine();
        ImGui::TextDisabled("Trained: %s", FormatDuration(duration).c_str());
    }

    ImGui::EndChild();
    ImGui::PopStyleVar();

    ImGui::Spacing();
    ImGui::PopID();
}

void JobMonitorPanel::RenderCancelDialog() {
    if (!show_cancel_dialog_) return;

    ImGui::OpenPopup("Cancel Job?");

    ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

    if (ImGui::BeginPopupModal("Cancel Job?", &show_cancel_dialog_, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("%s Are you sure you want to cancel:", ICON_FA_TRIANGLE_EXCLAMATION);
        ImGui::Spacing();
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "  %s", pending_cancel_name_.c_str());
        ImGui::Spacing();
        ImGui::Text("This will stop the job and cannot be undone.");
        ImGui::Spacing();

        if (!cancel_error_.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.3f, 0.3f, 1.0f), "%s %s", ICON_FA_TRIANGLE_EXCLAMATION, cancel_error_.c_str());
            ImGui::Spacing();
        }

        ImGui::Separator();
        ImGui::Spacing();

        if (ImGui::Button(ICON_FA_STOP " Cancel Job", ImVec2(120, 0))) {
            auto* client = GetDaemonClient();
            if (client && client->IsConnected()) {
                std::string error;
                if (client->CancelJob(pending_cancel_id_, error)) {
                    spdlog::info("Cancelled job: {}", pending_cancel_name_);
                    show_cancel_dialog_ = false;
                    RefreshJobs();
                } else {
                    cancel_error_ = error.empty() ? "Cancel failed" : error;
                }
            } else {
                cancel_error_ = "Daemon not connected";
            }
        }

        ImGui::SameLine();
        if (ImGui::Button("Keep Running", ImVec2(120, 0))) {
            show_cancel_dialog_ = false;
            cancel_error_.clear();
        }

        ImGui::EndPopup();
    }
}

void JobMonitorPanel::RefreshJobs() {
    jobs_.clear();
    auto* client = GetDaemonClient();
    if (client && client->IsConnected()) {
        // Get all jobs (including completed if filter is on)
        bool include_completed = show_completed_ || show_failed_;
        client->ListJobs(jobs_, include_completed);
    }
}

ImVec4 JobMonitorPanel::GetStatusColor(core::JobPhase phase) {
    switch (phase) {
        case core::JobPhase::Training: return ImVec4(0.3f, 0.8f, 0.3f, 1.0f);
        case core::JobPhase::Paused: return ImVec4(1.0f, 0.8f, 0.3f, 1.0f);
        case core::JobPhase::Finished: return ImVec4(0.3f, 0.6f, 0.9f, 1.0f);
        case core::JobPhase::Failed: return ImVec4(1.0f, 0.3f, 0.3f, 1.0f);
        default: return ImVec4(0.7f, 0.7f, 0.7f, 1.0f);
    }
}

std::string JobMonitorPanel::FormatDuration(int64_t seconds) {
    if (seconds < 60) {
        return std::to_string(seconds) + "s";
    } else if (seconds < 3600) {
        return std::to_string(seconds / 60) + "m " + std::to_string(seconds % 60) + "s";
    } else {
        int64_t hours = seconds / 3600;
        int64_t mins = (seconds % 3600) / 60;
        return std::to_string(hours) + "h " + std::to_string(mins) + "m";
    }
}

} // namespace cyxwiz::servernode::gui
