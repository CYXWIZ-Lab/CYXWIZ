#include "viewport.h"
#include "ui_buttons.h"
#include "icons.h"
#include "separate_windows.h"
#include "node_editor.h"
#include "panels/training_plot_panel.h"
#include "ui_tokens.h"
#include "compute_device_inventory.h"
#include "../core/training_trace_collector.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <utility>

#include <cyxwiz/cyxwiz.h>
#include <imgui.h>

namespace gui {
namespace {

const char* DeviceTypeName(int type) {
    switch (type) {
        case 0: return "CPU";
        case 1: return "CUDA";
        case 2: return "OpenCL";
        case 3: return "Metal (unsupported)";
        case 4: return "Vulkan (unsupported)";
        case 5: return "oneAPI";
        default: return "Unknown";
    }
}

std::optional<int> DeviceTypeFromExecutionBackend(
    const std::string& backend) {
    if (backend == "arrayfire_cpu") {
        return 0;
    }
    if (backend == "arrayfire_cuda") {
        return 1;
    }
    if (backend == "arrayfire_opencl") {
        return 2;
    }
    if (backend == "arrayfire_oneapi") {
        return 5;
    }
    return std::nullopt;
}

ImVec4 DeviceTypeColor(int type) {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    switch (type) {
        case 0: return cyxwiz::ui::SeriesColour(t, 0);
        case 1: return cyxwiz::ui::SeriesColour(t, 1);
        case 2: return cyxwiz::ui::SeriesColour(t, 2);
        case 5: return cyxwiz::ui::SeriesColour(t, 3);
        default: return t.pending;
    }
}

const CachedDeviceInfo* FindDevice(
    const std::vector<CachedDeviceInfo>& devices,
    int type,
    int device_id) {
    for (const auto& device : devices) {
        if (device.type == type && device.device_id == device_id) {
            return &device;
        }
    }
    return nullptr;
}

bool HasRunBoundDevice(const cyxwiz::TrainingDeviceTrace& trace) {
    return !trace.run_id.empty() && !trace.effective_backend.empty();
}

bool IsTrainingTraceActive(const cyxwiz::TrainingDeviceTrace& trace) {
    return trace.status == "running";
}

void SummaryRow(const char* label, const char* value) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::PushTextWrapPos(0.f);
    ImGui::TextDisabled("%s", label);
    ImGui::PopTextWrapPos();
    ImGui::TableNextColumn();
    ImGui::PushTextWrapPos(0.f);
    ImGui::TextUnformatted(value);
    ImGui::PopTextWrapPos();
}

}  // namespace

Viewport::Viewport() : show_window_(true), devices_initialized_(false) {
}

Viewport::~Viewport() = default;

void Viewport::Render() {
    if (!show_window_) return;

    if (editor_) editor_->Navigation().PrepareViewport();
    NextWindowMayLeave("Viewport");
    const bool expanded = ImGui::Begin("Viewport", &show_window_);
    TabMenu("Viewport", &show_window_);
    if (expanded) {
        if (editor_ && editor_->Navigation().DrawViewport(*editor_)) {
            ImGui::End();
            return;
        }
        const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
        ImGui::Separator();
        const bool columns = ImGui::GetContentRegionAvail().x >= 62.f * ImGui::GetFontSize() &&
            ImGui::BeginTable("##runtime_and_training", 2, ImGuiTableFlags_SizingStretchSame);
        if (columns) ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(t.accent_text, ICON_FA_CIRCLE_INFO " System Information");
        ImGui::TextDisabled("Engine %s", cyxwiz::GetVersionString());
        const float label_width = std::min(ImGui::GetContentRegionAvail().x * .46f,
            ImGui::CalcTextSize("Qualification evidence").x + ImGui::GetStyle().ItemSpacing.x);

        if (ImGui::CollapsingHeader("Compute runtime and devices", ImGuiTreeNodeFlags_DefaultOpen)) {
            try {
                if (!devices_initialized_ &&
                    !cyxwiz::HasActiveExecutionDeviceContext()) {
                    cached_devices_.clear();
                    const auto raw_devices = cyxwiz::DeviceInventoryForDisplay(refresh_devices_requested_);
                    refresh_devices_requested_ = false;
                    const auto snapshot = cyxwiz::GetRouteQualificationSnapshot();
                    cached_devices_.reserve(raw_devices.size());
                    for (const auto& device : raw_devices) {
                        CachedDeviceInfo cached;
                        cached.type = static_cast<int>(device.type);
                        cached.device_id = device.device_id;
                        cached.name = device.name;
                        cached.memory_total = device.memory_total;
                        cached.memory_available = device.memory_available;
                        cached.compute_units = device.compute_units;
                        cached.supports_fp64 = device.supports_fp64;
                        cached.supports_fp16 = device.supports_fp16;
                        cached.kind = static_cast<int>(device.kind);
                        cached.identity_confidence =
                            static_cast<int>(device.identity_confidence);
                        cached.provider = device.provider;
                        cached.driver_version = device.driver_version;
                        cached.physical_fingerprint =
                            device.physical_fingerprint;
                        cached.provider_known = device.provider_known;
                        cached.driver_version_known =
                            device.driver_version_known;
                        cached.physical_fingerprint_known =
                            device.physical_fingerprint_known;
                        cached.metadata_status =
                            static_cast<int>(device.metadata_status);
                        cached.device_selectable = device.device_selectable;
                        cached.execution_validated = device.execution_validated;
                        cached.name_is_fallback = device.name_is_fallback;
                        cached.memory_total_known = device.memory_total_known;
                        const auto qualification =
                            cyxwiz::EvaluateRouteQualification(device, snapshot);
                        if (cached.name_is_fallback &&
                            qualification.display_name_available) {
                            cached.name = qualification.display_name;
                            cached.name_from_qualification = true;
                        }
                        if (cached.kind == static_cast<int>(
                                cyxwiz::DeviceKind::Unknown) &&
                            qualification.device_kind_known) {
                            cached.kind = static_cast<int>(
                                qualification.device_kind);
                        }
                        cached.identity_source = qualification.identity_source;
                        cached.qualification_evidence_available =
                            qualification.evidence_available;
                        cached.matrix_qualified = qualification.qualified;
                        const auto authorization =
                            cyxwiz::EvaluateRouteTrainingAuthorization(
                                device, qualification);
                        cached.training_authorized = authorization.authorized;
                        cached.training_authorization_status =
                            static_cast<int>(authorization.status);
                        cached.qualification_matrix_id =
                            qualification.matrix_id;
                        cached.qualification_message = qualification.message;
                        cached.training_authorization_message =
                            authorization.message;
                        cached.failure_category =
                            cyxwiz::RouteFailureCategoryName(
                                authorization.failure.category);
                        cached.failed_operation = authorization.failure.operation;
                        cached.observed_failure =
                            authorization.failure.observed_fact;
                        cached.failure_interpretation =
                            authorization.failure.bounded_interpretation;
                        cached.recommended_action =
                            authorization.failure.recommended_action;
                        cached_devices_.push_back(std::move(cached));
                    }
                    devices_initialized_ = true;
                }

                const auto trace =
                    cyxwiz::TrainingTraceCollector::LatestDeviceTrace();
                const bool has_run_bound_device = HasRunBoundDevice(trace);
                const auto pending_selection =
                    cyxwiz::GetPendingExecutionDeviceSelection();
                const auto next_run_policy =
                    cyxwiz::GetSessionExecutionPolicy();
                const auto trace_type = has_run_bound_device
                    ? DeviceTypeFromExecutionBackend(trace.effective_backend)
                    : std::optional<int>{};
                const int run_bound_type = trace_type.has_value() ? *trace_type : -1;
                const int pending_type = pending_selection.has_value()
                    ? static_cast<int>(pending_selection->type)
                    : -1;
                const auto* pending_info = pending_selection.has_value()
                    ? FindDevice(cached_devices_,
                                 pending_type,
                                 pending_selection->device_id)
                    : nullptr;
                auto* process_device = cyxwiz::Device::GetCurrentDevice();
                if (has_run_bound_device || process_device) {
                    const int active_type = trace_type.has_value()
                        ? *trace_type
                        : (process_device
                               ? static_cast<int>(process_device->GetType())
                               : -1);
                    const int active_id = has_run_bound_device
                        ? trace.effective_device_id
                        : (process_device ? process_device->GetDeviceId() : -1);
                    const auto* active_info =
                        FindDevice(cached_devices_, active_type, active_id);
                    const std::string active_name = has_run_bound_device
                        ? (!trace.effective_device_name.empty()
                               ? trace.effective_device_name
                               : (active_info ? active_info->name
                                              : "Runtime device not in discovery list"))
                        : (active_info ? active_info->name
                                       : "Runtime device not in discovery list");
                    const char* source_label = has_run_bound_device
                        ? (IsTrainingTraceActive(trace)
                               ? "Current training trace"
                               : "Last training trace")
                        : "Process runtime";
                    const std::string backend_label = has_run_bound_device
                        ? trace.effective_backend
                        : DeviceTypeName(active_type);

                    ImGui::TextColored(DeviceTypeColor(active_type),
                                       "%s  %s",
                                       has_run_bound_device
                                           ? (IsTrainingTraceActive(trace)
                                                  ? "ACTIVE RUN"
                                                  : "LAST RUN")
                                           : "ACTIVE",
                                       DeviceTypeName(active_type));
                    if (ImGui::BeginTable("##active_runtime", 2,
                                          ImGuiTableFlags_SizingStretchProp |
                                              ImGuiTableFlags_BordersInnerV)) {
                        ImGui::TableSetupColumn("Label",
                                                ImGuiTableColumnFlags_WidthFixed,
                                                label_width);
                        ImGui::TableSetupColumn("Value",
                                                ImGuiTableColumnFlags_WidthStretch);
                        SummaryRow("Source", source_label);
                        if (has_run_bound_device) {
                            SummaryRow(
                                "Requested backend",
                                trace.requested_backend.empty()
                                    ? "Not recorded"
                                    : trace.requested_backend.c_str());
                            SummaryRow("Effective backend",
                                       backend_label.c_str());
                        } else {
                            SummaryRow("Backend", backend_label.c_str());
                        }
                        SummaryRow("Device", active_name.c_str());

                        if (has_run_bound_device) {
                            SummaryRow("Execution",
                                       trace.execution_validated
                                           ? "Validated"
                                           : "Not validated");
                            SummaryRow("Preflight",
                                       trace.preflight_stage.empty()
                                           ? "Not recorded"
                                           : trace.preflight_stage.c_str());
                            if (trace.selection_fallback_applied) {
                                SummaryRow("Selection fallback",
                                           "Applied to ArrayFire CPU");
                            }
                            SummaryRow(
                                "Requested verification",
                                !trace.requested_qualification_evidence_available
                                    ? "No evidence"
                                    : (trace.requested_route_qualified
                                           ? "Passed"
                                           : "Failed"));
                            SummaryRow(
                                "Effective verification",
                                !trace.effective_qualification_evidence_available
                                    ? "No evidence"
                                    : (trace.effective_route_qualified
                                           ? "Passed"
                                           : "Failed"));
                            SummaryRow(
                                "Qualification evidence",
                                cyxwiz::RouteQualificationEvidenceLabel(
                                    trace.effective_qualification_matrix_id));
                            SummaryRow(
                                "Identity",
                                trace.identity_confidence.empty()
                                    ? "Not recorded"
                                    : trace.identity_confidence.c_str());
                            SummaryRow(
                                "Physical identity",
                                trace.physical_fingerprint.empty()
                                    ? "Unknown"
                                    : trace.physical_fingerprint.c_str());
                        }

                        if (active_info) {
                            SummaryRow(
                                "Device kind",
                                cyxwiz::DeviceKindName(
                                    static_cast<cyxwiz::DeviceKind>(
                                        active_info->kind)));
                            if (!has_run_bound_device) {
                                SummaryRow(
                                    "Identity",
                                    cyxwiz::DeviceIdentityConfidenceName(
                                        static_cast<
                                            cyxwiz::DeviceIdentityConfidence>(
                                                active_info->identity_confidence)));
                            }
                            SummaryRow(
                                "Provider",
                                active_info->provider_known
                                    ? active_info->provider.c_str()
                                    : "Unknown");
                            SummaryRow(
                                "Driver",
                                active_info->driver_version_known
                                    ? active_info->driver_version.c_str()
                                    : "Unknown");
                            if (!has_run_bound_device) {
                                SummaryRow(
                                    "Physical identity",
                                    active_info->physical_fingerprint_known
                                        ? active_info->physical_fingerprint.c_str()
                                        : "Unknown");
                            }
                            const auto metadata_status =
                                static_cast<cyxwiz::DeviceMetadataStatus>(
                                    active_info->metadata_status);
                            SummaryRow("Metadata",
                                       cyxwiz::DeviceMetadataStatusName(
                                           metadata_status));
                            if (!has_run_bound_device) {
                                SummaryRow(
                                    "Route verification",
                                    !active_info->qualification_evidence_available
                                        ? "No evidence"
                                        : (active_info->matrix_qualified
                                               ? "Passed"
                                               : "Failed"));
                                SummaryRow(
                                    "Training authorization",
                                    cyxwiz::RouteTrainingAuthorizationStatusName(
                                        static_cast<
                                            cyxwiz::RouteTrainingAuthorizationStatus>(
                                                active_info
                                                    ->training_authorization_status)));
                                SummaryRow(
                                    "Qualification evidence",
                                    cyxwiz::RouteQualificationEvidenceLabel(
                                        active_info->qualification_matrix_id));
                            }
                        }

                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextDisabled("Device ID");
                        ImGui::TableNextColumn();
                        ImGui::Text("%d", active_id);

                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextDisabled("Total memory");
                        ImGui::TableNextColumn();
                        if (active_info && active_info->memory_total_known) {
                            const double total_gb =
                                active_info->memory_total /
                                (1024.0 * 1024.0 * 1024.0);
                            ImGui::Text("%.2f GB", total_gb);
                        } else {
                            ImGui::TextDisabled("Unknown");
                        }

                        if (has_run_bound_device) {
                            SummaryRow(
                                "Placement",
                                trace.placement_fingerprint.empty()
                                    ? "Not recorded"
                                    : trace.placement_fingerprint.c_str());
                            ImGui::TableNextRow();
                            ImGui::TableNextColumn();
                            ImGui::TextDisabled("Placement entries");
                            ImGui::TableNextColumn();
                            ImGui::Text(
                                "%llu",
                                static_cast<unsigned long long>(
                                    trace.placement_entry_count));
                            if (!trace.execution_policy.empty()) {
                                SummaryRow(
                                    "Run policy",
                                    cyxwiz::RecordedExecutionPolicyDisplayName(
                                        trace.execution_policy));
                            }
                        }

                        const auto selected_policy =
                            next_run_policy.value_or(
                                cyxwiz::ExecutionPolicy::Compatibility);
                        const std::string next_policy_label =
                            std::string(cyxwiz::ExecutionPolicyDisplayName(
                                selected_policy)) +
                            (next_run_policy.has_value() ? "" : " (default)");
                        SummaryRow("Next policy", next_policy_label.c_str());

                        if (pending_selection.has_value()) {
                            const std::string pending_backend =
                                cyxwiz::ExecutionDeviceSelectionBackendName(
                                    pending_selection->type);
                            const std::string pending_name = pending_info
                                ? pending_info->name
                                : "Queued device not in discovery list";
                            SummaryRow("Next backend", pending_backend.c_str());
                            SummaryRow("Next device", pending_name.c_str());

                            ImGui::TableNextRow();
                            ImGui::TableNextColumn();
                            ImGui::TextDisabled("Next device ID");
                            ImGui::TableNextColumn();
                            ImGui::Text("%d", pending_selection->device_id);
                        }
                        ImGui::EndTable();
                    }
                } else {
                    ImGui::TextColored(t.warning,
                                       "ArrayFire runtime device is unavailable");
                }

                ImGui::Spacing();
                ImGui::Text("Available devices (%zu)", cached_devices_.size());
                if (ImGui::GetContentRegionAvail().x > 22.f * ImGui::GetFontSize()) ImGui::SameLine();
                if (cyxwiz::ui::SecondaryButton(ICON_FA_ARROWS_ROTATE " Refresh##viewport_devices")) {
                    RefreshDevices();
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "Re-enumerate available devices; queued selection is applied at training start");
                }

                if (cached_devices_.empty()) {
                    ImGui::TextDisabled("%s", devices_initialized_ ? "No compute devices discovered" :
                                        "Device discovery will resume when the active run releases the device.");
                } else {
                    for (const auto& device : cached_devices_) {
                        const bool is_run_bound =
                            has_run_bound_device && trace_type.has_value() &&
                            run_bound_type == device.type &&
                            trace.effective_device_id == device.device_id;
                        const bool is_process_active =
                            !has_run_bound_device && process_device &&
                            static_cast<int>(process_device->GetType()) ==
                                device.type &&
                            process_device->GetDeviceId() == device.device_id;
                        const bool is_pending =
                            pending_selection.has_value() &&
                            pending_type == device.type &&
                            pending_selection->device_id == device.device_id;
                        ImGui::PushID(device.type);
                        ImGui::PushID(device.device_id);
                        const auto title = device.name + "  [" + DeviceTypeName(device.type) + ":" +
                                           std::to_string(device.device_id) + "]";
                        const bool details = ImGui::TreeNodeEx("##device", ImGuiTreeNodeFlags_SpanAvailWidth,
                                                               "%s", title.c_str());
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", title.c_str());
                        if (details) {
                            ImGui::TextDisabled(
                                "kind=%s identity=%s provider=%s",
                                cyxwiz::DeviceKindName(
                                    static_cast<cyxwiz::DeviceKind>(device.kind)),
                                cyxwiz::DeviceIdentityConfidenceName(
                                    static_cast<
                                        cyxwiz::DeviceIdentityConfidence>(
                                            device.identity_confidence)),
                                device.provider_known ? device.provider.c_str()
                                                      : "unknown");
                            if (device.name_from_qualification) {
                                ImGui::TextDisabled("Evidence identity");
                            } else if (device.name_is_fallback) {
                                ImGui::TextDisabled("Fallback label");
                            }
                            if (device.metadata_status ==
                                    static_cast<int>(
                                        cyxwiz::DeviceMetadataStatus::Unsupported) ||
                                device.metadata_status ==
                                    static_cast<int>(
                                        cyxwiz::DeviceMetadataStatus::Failed)) {
                                ImGui::TextDisabled("Metadata limited");
                            }
                            if (!device.qualification_evidence_available) {
                                ImGui::TextDisabled("No verification evidence");
                            } else {
                                ImGui::TextColored(
                                    device.matrix_qualified
                                        ? t.success
                                        : t.caution,
                                    "%s",
                                    device.matrix_qualified ? "Verification passed"
                                                            : "Verification failed");
                            }
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip(
                                    "%s\nEvidence: %s\nAuthorization: %s",
                                    device.qualification_message.c_str(),
                                    cyxwiz::RouteQualificationEvidenceLabel(
                                        device.qualification_matrix_id),
                                    device.training_authorization_message.c_str());
                            }
                            if (device.matrix_qualified) {
                                ImGui::TextColored(
                                    device.training_authorized
                                        ? t.success
                                        : t.info,
                                    "%s",
                                    device.training_authorized
                                        ? "Training ready"
                                        : "Diagnostic only");
                            }
                            if (is_run_bound || is_process_active) {
                                ImGui::TextColored(DeviceTypeColor(device.type),
                                                   "%s",
                                                   is_run_bound
                                                       ? (IsTrainingTraceActive(trace)
                                                              ? "Active run"
                                                              : "Last run")
                                                       : "Active");
                            }
                            if (is_pending) {
                                ImGui::TextColored(DeviceTypeColor(device.type),
                                                   "Next run");
                            }
                            ImGui::TreePop();
                        }
                        ImGui::PopID();
                        ImGui::PopID();
                    }
                }

                ImGui::Spacing();
                ImGui::TextWrapped(
                    "Training trace reports the run-bound ArrayFire "
                    "backend/device when a run exists. Process runtime is shown "
                    "only when no run-bound trace is available. Preferences "
                    "selection is shown separately as Next run and is applied at "
                    "training start.");
            } catch (const std::exception& error) {
                ImGui::TextColored(t.error,
                                   "Device query failed: %s",
                                   error.what());
            }

        }
        ImGui::PopTextWrapPos();
        if (columns) ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0.f);
        cyxwiz::training_dashboard::HeaderFacts facts;
        cyxwiz::TrainingStatusSnapshot training;
        const bool has_training_panel = training_panel_ != nullptr;
        if (has_training_panel) {
            training = training_panel_->GetStatusSnapshot(&facts);
        }
        const bool has_training_summary =
            has_training_panel &&
            (training.has_data || training.is_training || training.is_preparing ||
             training.preparation_failed || !training.terminal_status.empty());

        if (ImGui::CollapsingHeader("Training summary", ImGuiTreeNodeFlags_DefaultOpen)) {

            if (!has_training_summary) {
                ImGui::TextDisabled("No active or completed training run");
            } else {
                const char* status = "Last run";
                ImVec4 status_color = t.pending;
                if (training.preparation_failed) {
                    status = "Preparation failed";
                    status_color = t.error;
                } else if (training.is_preparing) {
                    status = "Preparing";
                    status_color = t.running;
                } else if (training.is_training) {
                    status = "Training";
                    status_color = t.running;
                } else if (!training.terminal_status.empty()) {
                    status = training.terminal_status.c_str();
                    status_color = training.terminal_status == "completed"
                        ? t.success
                        : t.caution;
                }

                ImGui::Text("Status:");
                ImGui::SameLine();
                ImGui::TextColored(status_color, "%s", status);

                // Use the Dashboard's units and outcome rules, including regression
                // and preference tests. These fields belong to the same locked run.
                cyxwiz::training_dashboard::RunFacts run;
                run.training = training.is_training;
                run.total_seconds = training.total_training_time;
                run.current_epoch = training.current_epoch;
                run.last_executed_epoch = training.last_executed_epoch;
                run.total_epochs = training.total_epochs;
                run.current_batch = training.current_batch;
                run.total_batches = training.total_batches;
                const auto header = cyxwiz::training_dashboard::BuildHeader(run, facts);
                if (!header.data.empty()) ImGui::TextWrapped("%s", header.data.c_str());
                if (!header.outcome.empty()) ImGui::TextWrapped("%s", header.outcome.c_str());
                else if (!training.status_message.empty()) ImGui::TextWrapped("%s", training.status_message.c_str());
                if (!header.active_model.empty())
                    ImGui::TextWrapped("%s %s", header.active_model.c_str(), header.active_model_detail.c_str());
                if (!header.test.empty())
                    ImGui::TextColored(t.success, "%s %s", header.test.c_str(), header.test_detail.c_str());
                if (training.is_preparing) {
                    ImGui::ProgressBar(
                        std::clamp(training.preparation_progress, 0.0f, 1.0f),
                        ImVec2(-1.0f, 0.0f));
                }

                if (!training.is_training &&
                    training.total_epochs > 0 &&
                    !training.terminal_status.empty()) {
                    ImGui::Text("Executed epochs: %d / %d",
                                training.last_executed_epoch,
                                training.total_epochs);
                    if (training.current_epoch >
                        training.last_executed_epoch) {
                        ImGui::TextDisabled("Stopped during epoch %d",
                                            training.current_epoch);
                    }
                } else if (training.current_epoch > 0) {
                    if (training.total_epochs > 0) {
                        ImGui::Text("Epoch: %d / %d",
                                    training.current_epoch,
                                    training.total_epochs);
                    } else {
                        ImGui::Text("Epoch: %d", training.current_epoch);
                    }
                }
                if (training.is_training && training.total_batches > 0) {
                    ImGui::Text("Batch: %d / %d",
                                training.current_batch,
                                training.total_batches);
                }

                if (ImGui::BeginTable("##training_metrics", 3,
                                      ImGuiTableFlags_SizingStretchProp |
                                          ImGuiTableFlags_BordersInnerV |
                                          ImGuiTableFlags_RowBg)) {
                    ImGui::TableSetupColumn("Metric");
                    ImGui::TableSetupColumn("Train");
                    ImGui::TableSetupColumn("Validation");
                    ImGui::TableHeadersRow();

                    if (training.train_loss) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted("Loss");
                        ImGui::TableNextColumn();
                        ImGui::Text("%.6f", *training.train_loss);
                        ImGui::TableNextColumn();
                        if (training.val_loss) {
                            ImGui::Text("%.6f", *training.val_loss);
                        } else {
                            ImGui::TextDisabled("--");
                        }
                    }

                    if (training.train_accuracy >= 0.0) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted("Accuracy");
                        ImGui::TableNextColumn();
                        ImGui::Text("%.2f%%", training.train_accuracy);
                        ImGui::TableNextColumn();
                        if (training.val_accuracy >= 0.0) {
                            ImGui::Text("%.2f%%", training.val_accuracy);
                        } else {
                            ImGui::TextDisabled("--");
                        }
                    }
                    ImGui::EndTable();
                }

                for (const auto& metric : training.latest_custom_metrics) {
                    ImGui::Text("%s: %.4f",
                                metric.first.c_str(),
                                metric.second);
                }
                if (training.samples_per_second > 0.0f) {
                    ImGui::Text("Throughput: %.0f samples/s",
                                training.samples_per_second);
                }
                if (!training.is_training && training.total_training_time > 0.0f) {
                    ImGui::Text("Run time: %.1f s", training.total_training_time);
                }
                if (!training.is_training && training.checkpoint_epoch > 0) {
                    ImGui::Text("Restored checkpoint epoch: %d",
                                training.checkpoint_epoch);
                    if (training.checkpoint_step > 0) {
                        ImGui::Text("Restored checkpoint step: %d",
                                    training.checkpoint_step);
                    }
                }
                if (!training.is_training &&
                    !training.active_model_provenance.empty()) {
                    ImGui::Text("Active model provenance: %s",
                                training.active_model_provenance.c_str());
                }
                if (!training.is_training &&
                    !training.checkpoint_used.empty()) {
                    ImGui::TextWrapped("Active checkpoint: %s",
                                       training.checkpoint_used.c_str());
                }
                ImGui::TextDisabled("Metric samples: %zu", training.metric_points);
            }

        }
        ImGui::Spacing();
        const bool busy = has_training_panel &&
                          (training.is_training || training.is_preparing);
        ImGui::Text("Engine status:");
        ImGui::SameLine();
        ImGui::TextColored(
            busy ? t.running
                 : t.text_dim,
            "%s",
            training.is_preparing ? "Preparing"
                                  : (training.is_training ? "Training" : "Ready"));
        ImGui::PopTextWrapPos();
        if (columns) ImGui::EndTable();
    }
    ImGui::End();
}

void Viewport::RefreshDevices() {
    refresh_devices_requested_ = true;
    devices_initialized_ = false;
}

}  // namespace gui
