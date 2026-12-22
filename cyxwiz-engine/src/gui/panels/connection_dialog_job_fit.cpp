// Server Connection: "Will this job fit on the node?" (TOFIX118 P4 GUI).
// The Engine measures the job once (one training step on this machine,
// ProbeGraphJobMemory) and compares it with the reserved node's device using
// the node's own admission rule; the node still checks before it starts.
#include "connection_dialog.h"

#include "../icons.h"
#include "../node_editor.h"
#include "../../core/project_manager.h"
#include "../../core/graph_job_memory_probe.h"
#include "../../core/training_activity.h"
#include "../ui_buttons.h"

#include <cyxwiz/device.h>
#include <imgui.h>

#include <algorithm>
#include <functional>

namespace cyxwiz {

namespace {

const ImVec4 kVerified(0.24f, 0.84f, 0.55f, 1.0f);
const ImVec4 kFailed(0.96f, 0.63f, 0.29f, 1.0f);
const ImVec4 kPending(0.70f, 0.65f, 1.00f, 1.0f);
const ImVec4 kNotYet(0.64f, 0.69f, 0.78f, 1.0f);

ImVec4 KindColor(RemoteStatusKind kind) {
    switch (kind) {
        case RemoteStatusKind::Ok: return kVerified;
        case RemoteStatusKind::Failed: return kFailed;
        case RemoteStatusKind::Pending: return kPending;
        case RemoteStatusKind::None: break;
    }
    return kNotYet;
}

}  // namespace

void ConnectionDialog::RefreshGraph(bool force) {
    if (!node_editor_) return;
    const double now = ImGui::GetTime();
    if (!force && now < graph_next_check_) return;
    graph_next_check_ = now + 1.0;

    std::string graph_json = node_editor_->GetGraphJson();
    const auto& root = ProjectManager::Instance().GetProjectRoot();
    const auto selected = Device::GetProcessDevice();
    const int type = selected ? static_cast<int>(selected->type) : -1;
    const int id = selected ? selected->device_id : -1;
    if (!estimate_.Select(std::move(graph_json), root, type, id)) return;
    last_rejection_reason_.clear();
    graph_known_ = estimate_.HasGraph();
    graph_loop_ = graph_known_ ? cyxwiz::GraphJobLoopSettings(estimate_.Graph()) : cyxwiz::GraphLoopSettings{};
}

void ConnectionDialog::RenderTrainingLoopLine() const {
    const std::string line = graph_known_
        ? TrainingLoopLine(graph_loop_.epochs, graph_loop_.batch_size, graph_loop_.from_data_loader)
        : std::string("Open a graph to train: its Data Loader node sets the epochs and the batch size.");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kNotYet, "%s", line.c_str());
    ImGui::PopTextWrapPos();
}

void ConnectionDialog::UpdateJobEstimate() {
    estimate_.Poll(TrainingActivity::Busy(), [](const std::string& graph, const std::string& root) {
        return std::async(std::launch::async, [graph = std::string(graph), root]() mutable {
            Device::ActivateProcessDeviceOnThisThread();
            GraphTrainingJobRequest request;
            request.graph_json = std::move(graph);
            request.dataset_files = DataInputFiles(request.graph_json, root);
            auto probe = ProbeGraphJobMemory(std::move(request));
            JobFitInputs inputs;
            inputs.estimate = probe.busy ? JobEstimateState::Waiting :
                              probe.ok ? JobEstimateState::Ready : JobEstimateState::Failed;
            inputs.training_bytes = probe.training_bytes;
            inputs.estimate_backend = std::move(probe.backend);
            inputs.estimate_device = std::move(probe.device_name);
            inputs.estimate_error = std::move(probe.error);
            inputs.estimate_data_error = probe.failure == TrainingFailureKind::DataError;
            return inputs;
        });
    });
}

JobFitCard ConnectionDialog::CurrentJobFitCard() const {
    auto inputs = estimate_.Result();
    inputs.node_device = reserved_node_.device_type;
    inputs.node_device_bytes = static_cast<std::uint64_t>(std::max<long long>(0, reserved_node_.vram_bytes));
    inputs.rejection_reason = last_rejection_reason_;
    return BuildJobFitCard(inputs);
}

void ConnectionDialog::RenderJobFitCard(const JobFitCard& card) {
    ImGui::PushID("job_fit");
    if (ImGui::BeginChild("##card", ImVec2(0.0f, 0.0f),
                          ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY |
                              ImGuiChildFlags_AlwaysUseWindowPadding)) {
        const ImVec4 muted = ImGui::GetStyle().Colors[ImGuiCol_TextDisabled];
        ImGui::TextUnformatted("Will this job fit on the node?");
        ImGui::SameLine();
        const float status_width = ImGui::CalcTextSize(card.status.c_str()).x;
        ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - status_width));
        ImGui::TextColored(KindColor(card.kind), "%s", card.status.c_str());
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(muted, "%s", card.note.c_str());
        ImGui::PopTextWrapPos();

        if (card.has_bars) {
            if (ImGui::BeginTable("##fit", 2, ImGuiTableFlags_SizingStretchProp)) {
                const auto row = [&](const char* key, const std::string& value) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextColored(muted, "%s", key);
                    ImGui::TableNextColumn();
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextUnformatted(value.c_str());
                    ImGui::PopTextWrapPos();
                };
                row("This job needs", card.needs);
                row(card.device_label.c_str(), card.has);
                ImGui::EndTable();
            }
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, KindColor(card.kind));
            ImGui::ProgressBar(static_cast<float>(card.fill), ImVec2(-1.0f, 8.0f), "");
            ImGui::PopStyleColor();
        }
        if (card.has_reason) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kFailed, "%s", card.reason.c_str());
            ImGui::TextColored(muted, "%s", card.next.c_str());
            ImGui::PopTextWrapPos();
        }
        if (ui::LinkButton(fit_details_open_ ? "Hide##fit" : "Details##fit")) {
            fit_details_open_ = !fit_details_open_;
        }
        if (fit_details_open_ && ImGui::BeginTable("##fit_details", 2, ImGuiTableFlags_SizingStretchProp)) {
            for (const auto& [key, value] : card.details) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(muted, "%s", key.c_str());
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(value.c_str());
            }
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
    ImGui::PopID();
}

}  // namespace cyxwiz
