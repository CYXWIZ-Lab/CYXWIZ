#include "toolbar.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../../core/async_task_manager.h"
#include "../../core/addon_pack_files.h"
#include "../../core/user_folders.h"
#include "../../core/backend_pack_catalog_adapter.h"
#include "../../core/backend_pack_manager_model.h"
#include "../../core/backend_pack_qualification_adapter.h"
#include "../../core/compute_runtime_paths.h"
#include "../../core/installer_catalog_arguments.h"
#include "../../core/route_qualification_snapshot.h"
#include "../../core/window_manager.h"
#include "backend_pack_maintenance_request.h"
#include "backend_pack_lifecycle_service.h"
#include "backend_pack_platform.h"
#include "../ui_tokens.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cyxwiz/cyxwiz.h>
#include <imgui.h>

namespace cyxwiz {
namespace {

// The device type of an active backend pack; none for a name this build
// does not know (never a guess).
std::optional<DeviceType> PackDeviceType(const std::string& backend) {
    if (backend == "cpu") return DeviceType::CPU;
    if (backend == "cuda") return DeviceType::CUDA;
    if (backend == "opencl") return DeviceType::OPENCL;
    if (backend == "oneapi") return DeviceType::ONEAPI;
    return std::nullopt;
}

std::string PackBackendId(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "cpu";
        case DeviceType::CUDA: return "cuda";
        case DeviceType::OPENCL: return "opencl";
        case DeviceType::ONEAPI: return "oneapi";
        default: return "unknown";
    }
}

const char* PackDisplayName(const std::string& backend) {
    if (backend == "cpu") return "CPU base";
    if (backend == "cuda") return "CUDA";
    if (backend == "opencl") return "OpenCL";
    if (backend == "oneapi") return "oneAPI";
    return backend.c_str();
}

std::string JoinOrUnavailable(const std::vector<std::string>& values) {
    if (values.empty()) return "Unavailable from current signed catalog";
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) result += ", ";
        result += value;
    }
    return result;
}

std::filesystem::path BackendPackInstallerPath() {
    std::filesystem::path path = core::WindowManager::GetExecutablePath();
    path.replace_filename(
        runtime::CurrentBackendPackInstallerExecutableName());
    return path;
}

std::filesystem::path BackendPackManagerPath() {
    std::filesystem::path path = core::WindowManager::GetExecutablePath();
#ifdef _WIN32
    path.replace_filename("cyxwiz-installer.exe");
#else
    path.replace_filename("cyxwiz-installer");
#endif
    return path;
}

std::string CurrentUtc() {
    const auto now = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    std::ostringstream stream;
    stream << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return stream.str();
}

std::shared_ptr<runtime::BackendPackLifecycleService> CreatePackService(
    const std::filesystem::path& runtime_root,
    const std::shared_ptr<RouteQualificationService>& qualification_service,
    std::string& error) {
    auto verifier = runtime::LoadBackendPackMetadataVerifier(
        runtime_root / "trust" / "trusted-keys.json", GetVersionString(), error);
    if (!verifier) return {};
    std::filesystem::path probe = core::WindowManager::GetExecutablePath();
#ifdef _WIN32
    probe.replace_filename("cyxwiz-route-probe.exe");
#else
    probe.replace_filename("cyxwiz-route-probe");
#endif
    BackendPackQualificationAdapterOptions options;
    options.runtime_root = runtime_root;
    options.probe_executable = probe;
    options.cache_path = GetRouteQualificationCachePath();
    return std::make_shared<runtime::BackendPackLifecycleService>(
        runtime_root, std::move(*verifier),
        runtime::BackendPackExecutionActiveCheck{},
        CreateBackendPackQualificationHook(
            qualification_service, std::move(options)));
}

bool SameRuntimeIdentity(
    const runtime::ActiveRuntimeState& active,
    const RuntimeQualificationIdentity& identity) {
    if (active.runtime_set_id != identity.runtime_set_id ||
        active.generation != identity.generation ||
        active.base_pack_id != identity.base_pack_id ||
        active.packs.size() != identity.backend_packs.size()) {
        return false;
    }
    for (const auto& pack : active.packs) {
        const auto match = std::find_if(
            identity.backend_packs.begin(), identity.backend_packs.end(),
            [&](const auto& candidate) {
                return PackBackendId(candidate.type) == pack.backend &&
                       candidate.pack_id == pack.pack_id;
            });
        if (match == identity.backend_packs.end()) return false;
    }
    return true;
}

}  // namespace

bool ToolbarPanel::RenderBackendManagerSection(bool training_active) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto qualification_task =
        route_qualification_task_id_ == 0
            ? std::shared_ptr<AsyncTask>{}
            : AsyncTaskManager::Instance().GetTask(
                  route_qualification_task_id_);
    const bool qualification_running =
        qualification_task &&
        (qualification_task->GetState() == TaskState::Pending ||
         qualification_task->GetState() == TaskState::Running);
    std::string identity_error;
    const auto identity =
        ReadActiveRuntimeQualificationIdentity(identity_error);
    const auto runtime_root = core::InstalledRuntimeRoot();
    const auto installer_manager = BackendPackManagerPath();
    const bool installer_manager_available =
        !runtime_root.empty() && runtime_root.is_absolute() &&
        std::filesystem::is_regular_file(installer_manager);
    runtime::ActiveRuntimeState next_runtime;
    std::string next_runtime_error;
    const bool next_runtime_available =
        !runtime_root.empty() && runtime_root.is_absolute() &&
        runtime::LoadActiveRuntimeState(
            runtime_root / "active-runtime.json", next_runtime,
            next_runtime_error);
    if (runtime_root != backend_pack_runtime_root_) {
        backend_pack_runtime_root_ = runtime_root;
        backend_pack_lifecycle_service_.reset();
        backend_pack_catalog_records_.clear();
        backend_pack_catalog_loaded_ = false;
        backend_pack_catalog_available_ = false;
        backend_pack_catalog_message_.clear();
    }
    if (next_runtime_available && !backend_pack_catalog_loaded_) {
        backend_pack_catalog_loaded_ = true;
        backend_pack_catalog_available_ = false;
        backend_pack_catalog_records_.clear();
        std::string catalog_error;
        if (!backend_pack_lifecycle_service_) {
            backend_pack_lifecycle_service_ = CreatePackService(
                runtime_root, route_qualification_service_, catalog_error);
        }
        runtime::VerifiedBackendPackCatalogSnapshot snapshot;
        if (backend_pack_lifecycle_service_ &&
            backend_pack_lifecycle_service_->ReadCatalogSnapshot(
                CurrentUtc(), snapshot, catalog_error)) {
            // Add-ons (plugin packs) are active in their own state file; a
            // broken file reads as none installed, with its reason below.
            runtime::ActivePluginsState active_plugins;
            std::string plugins_error;
            runtime::LoadActivePluginsState(
                runtime_root / runtime::kActivePluginsFileName,
                active_plugins, plugins_error);
            backend_pack_lifecycle_service_->ReadInstalledMetadata(
                runtime_root, next_runtime, snapshot);
            backend_pack_catalog_records_ = BuildBackendPackCatalogRecords(
                snapshot, next_runtime, active_plugins);
            // An installed add-on whose files differ from its signed package
            // is Damaged on its card, with Repair. Hashing every add-on takes
            // 0.1-1 s (more on a first read): off the UI thread, the cards say
            // "Checking..." meanwhile.
            MarkAddOnFileChecksPending(backend_pack_catalog_records_);
            const std::uint64_t generation = ++addon_file_check_generation_;
            auto checked = std::make_shared<std::vector<BackendPackManagerRecord>>(
                backend_pack_catalog_records_);
            AsyncTaskManager::Instance().RunAsync(
                "Checking add-on files",
                [checked, runtime_root](LambdaTask& task) {
                    CheckInstalledAddOnFiles(*checked, runtime_root, GetVersionString());
                    task.MarkCompleted("Add-on files checked");
                },
                nullptr,
                [this, checked, generation](bool, const std::string&) {
                    // A newer read of the catalog replaced the records meanwhile.
                    if (generation != addon_file_check_generation_) return;
                    MergeAddOnFileChecks(backend_pack_catalog_records_, *checked);
                },
                addon_file_check_owner_);
            backend_pack_catalog_available_ = true;
            backend_pack_catalog_message_ = BackendPackCatalogSummary(
                snapshot.catalog.catalog_id, backend_pack_catalog_records_);
            if (!plugins_error.empty()) {
                backend_pack_catalog_message_ +=
                    " Installed add-ons could not be read: " + plugins_error;
            }
        } else {
            backend_pack_catalog_message_ = catalog_error.empty()
                ? "No current signed backend-pack catalog is available."
                : catalog_error;
        }
    }
    const bool current_matches_next =
        next_runtime_available && identity.has_value() &&
        SameRuntimeIdentity(next_runtime, *identity);
    const auto evidence = GetRouteQualificationSnapshot();
    const bool evidence_matches_runtime =
        current_matches_next && evidence.has_value() &&
        evidence->runtime_set_id == identity->runtime_set_id &&
        evidence->runtime_generation == identity->generation &&
        evidence->base_pack_id == identity->base_pack_id;

    std::vector<BackendPackManagerRecord> records =
        backend_pack_catalog_records_;
    if (next_runtime_available) {
        const auto add_record = [&](DeviceType type, const std::string& pack_id) {
            const auto existing = std::find_if(
                records.begin(), records.end(), [&](const auto& record) {
                    return record.installed_pack_id == pack_id ||
                           record.pack_id == pack_id;
                });
            if (existing != records.end()) return;
            BackendPackManagerRecord record;
            record.backend = PackBackendId(type);
            record.pack_id = pack_id;
            record.installed_pack_id = pack_id;
            record.installed = true;
            record.active = true;
            records.push_back(std::move(record));
        };
        add_record(DeviceType::CPU, next_runtime.base_pack_id);
        for (const auto& pack : next_runtime.packs) {
            if (const auto type = PackDeviceType(pack.backend)) {
                add_record(*type, pack.pack_id);
            }
        }
    }
    if (evidence_matches_runtime) {
        for (auto& record : records) {
            for (const auto& route : evidence->routes) {
                const auto installed_id = record.installed_pack_id.empty()
                    ? record.pack_id : record.installed_pack_id;
                if (PackBackendId(route.type) != record.backend ||
                    route.pack_id != installed_id) {
                    continue;
                }
                record.qualification_evidence_available = true;
                record.training_authorized =
                    record.training_authorized || route.certified;
            }
        }
    }

    runtime::BackendPackMaintenanceRequest pending_request;
    std::string pending_error;
    const bool maintenance_pending =
        next_runtime_available &&
        runtime::LoadBackendPackMaintenanceRequest(
            runtime_root, pending_request, pending_error);
    std::error_code pending_filesystem_error;
    const bool pending_file_present =
        next_runtime_available && std::filesystem::exists(
            runtime::BackendPackMaintenanceRequestPath(runtime_root),
            pending_filesystem_error);
    backend_pack_maintenance_queued_ = pending_file_present;
    std::string rollback_error;
    const bool rollback_available =
        next_runtime_available &&
        runtime::HasValidBackendPackRollback(
            runtime_root, next_runtime, rollback_error);

    BackendPackManagerContext context;
    context.packaged_runtime = next_runtime_available;
    context.operation_running = qualification_running;
    context.training_active = training_active;
    // Maintenance is queued for the bootstrapper so the running process
    // never mutates loaded DLLs.
    context.catalog_available = backend_pack_catalog_available_;
    context.delivery_available = installer_manager_available;
    context.repair_available =
        next_runtime_available &&
        std::filesystem::is_regular_file(BackendPackInstallerPath());
    context.maintenance_available = next_runtime_available;
    context.maintenance_identity_matches = current_matches_next;
    context.maintenance_pending = pending_file_present;
    context.rollback_available = rollback_available;

    bool verify_requested = false;
    if (!ImGui::CollapsingHeader(
            ICON_FA_CUBES " Installed packs",
            ImGuiTreeNodeFlags_DefaultOpen)) {
        return false;
    }

    if (!next_runtime_error.empty()) {
        ImGui::TextColored(
            t.error,
            "%s %s", ICON_FA_TRIANGLE_EXCLAMATION,
            next_runtime_error.c_str());
    } else if (!next_runtime_available) {
        ImGui::TextDisabled(
            "Development runtime: signed backend-pack installation and maintenance are unavailable.");
    } else {
        ImGui::TextDisabled(
            "Next launch: runtime set %s, generation %llu%s",
            next_runtime.runtime_set_id.c_str(),
            static_cast<unsigned long long>(next_runtime.generation),
            current_matches_next ? " (current process)" : " (restart pending)");
    }
    if (!identity_error.empty()) {
        ImGui::TextColored(
            t.error,
            "%s Current process identity: %s",
            ICON_FA_TRIANGLE_EXCLAMATION, identity_error.c_str());
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(
        backend_pack_catalog_available_
            ? t.info
            : t.warning,
        "%s %s", ICON_FA_CIRCLE_INFO,
        backend_pack_catalog_message_.empty()
            ? "Signed catalog has not been loaded."
            : backend_pack_catalog_message_.c_str());
    ImGui::PopTextWrapPos();
    if (next_runtime_available) {
        if (ui::SecondaryButton("Refresh signed catalog")) {
            backend_pack_catalog_loaded_ = false;
        }
        ImGui::SameLine();
    }
    if (ui::SecondaryButton(
            "Open CyxWiz Installer...", installer_manager_available,
            "The standalone installer is available in packaged desktop builds")) {
        // With the catalog this Engine was started with (--metadata-root, --offline)
        core::WindowManager::LaunchExecutable(
            installer_manager.string(),
            core::WithInstallerCatalog({"--runtime-root", runtime_root.string()},
                                       core::EngineInstallerCatalog()));
    }
    if (ImGui::IsItemHovered() && installer_manager_available) {
        ImGui::SetTooltip(
            "Package selection and downloads open in the standalone CyxWiz Installer.");
    }
    if (maintenance_pending) {
        ImGui::TextColored(
            t.info,
            "%s Queued for exit: %s%s%s",
            ICON_FA_CLOCK,
            runtime::BackendPackMaintenanceActionName(
                pending_request.action),
            pending_request.pack_id.empty() ? "" : " ",
            pending_request.pack_id.c_str());
    } else if (pending_file_present) {
        ImGui::TextColored(
            t.error,
            "%s Pending maintenance request is invalid: %s",
            ICON_FA_TRIANGLE_EXCLAMATION, pending_error.c_str());
    }
    ImGui::Spacing();

    if (records.empty()) {
        ImGui::TextDisabled("No packaged backend-pack inventory is available.");
    } else if (ImGui::BeginTable(
                   "BackendPackManagerTable", 4,
                   ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg |
                       ImGuiTableFlags_SizingStretchProp |
                       ImGuiTableFlags_PadOuterX)) {
        ImGui::TableSetupColumn("Pack", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("##details", ImGuiTableColumnFlags_WidthFixed,
                                ui::ButtonWidth("Details", ui::ButtonSize::Small));
        ImGui::TableSetupColumn("##actions", ImGuiTableColumnFlags_WidthFixed,
                                ui::ButtonWidth("Actions", ui::ButtonSize::Small));
        for (const auto& record : records) {
            // Add-ons have their own cards below the table.
            if (record.pack_kind == BackendPackRecordKind::Plugin) continue;
            ImGui::PushID(record.pack_id.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%s", PackDisplayName(record.backend));
            if (record.download_size_bytes > 0) {
                ImGui::SameLine();
                ImGui::TextDisabled(
                    "%s", FormatBackendPackByteSize(record.download_size_bytes).c_str());
            }
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", record.pack_id.c_str());
            if (!record.installed_pack_id.empty() &&
                record.installed_pack_id != record.pack_id) {
                ImGui::TextDisabled(
                    "Installed: %s", record.installed_pack_id.c_str());
            }
            ImGui::PopTextWrapPos();

            ImGui::TableNextColumn();
            const char* state = record.active
                ? (current_matches_next ? "Active" : "Next launch")
                : (!record.installed_pack_id.empty()
                       ? "Update available" : "Available");
            ImGui::TextColored(
                record.active
                    ? t.success
                    : t.text_dim,
                "%s", state);
            ImGui::SameLine();
            ImGui::TextDisabled(
                "· %s", BackendPackCatalogSupportName(record.catalog_support));
            if (!record.qualification_evidence_available) {
                ImGui::TextDisabled("Routes not verified yet");
            } else if (record.training_authorized) {
                ImGui::TextColored(t.success,
                                   "At least one route verified");
            } else {
                ImGui::TextColored(t.warning,
                                   "No verified route");
            }

            ImGui::TableNextColumn();
            const bool details_open = backend_pack_details_id_ == record.pack_id;
            if (ui::LinkButton(details_open ? "Hide" : "Details")) {
                backend_pack_details_id_ =
                    details_open ? std::string{} : record.pack_id;
            }

            ImGui::TableNextColumn();
            if (ui::SecondaryButton("Actions")) {
                ImGui::OpenPopup("pack_actions");
            }
            if (ImGui::BeginPopup("pack_actions")) {
                const auto menu_item = [](const char* label,
                                          const BackendPackActionDecision& decision) {
                    const bool clicked =
                        ImGui::MenuItem(label, nullptr, false, decision.enabled);
                    if (!decision.enabled && !decision.reason.empty() &&
                        ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("%s", decision.reason.c_str());
                    }
                    return clicked && decision.enabled;
                };
                if (menu_item("Verify this pack's routes",
                              EvaluateBackendPackAction(
                                  BackendPackAction::Verify, context, &record))) {
                    backend_pack_verify_backend_ = record.backend;
                    verify_requested = true;
                }
                if (menu_item("Install...",
                              EvaluateBackendPackAction(
                                  BackendPackAction::Install, context, &record))) {
                    core::WindowManager::LaunchExecutable(
                        installer_manager.string(),
                        core::WithInstallerCatalog(
                            {"--runtime-root", runtime_root.string(), "--select", record.pack_id},
                            core::EngineInstallerCatalog()));
                }
                if (menu_item("Update...",
                              EvaluateBackendPackAction(
                                  BackendPackAction::Update, context, &record))) {
                    core::WindowManager::LaunchExecutable(
                        installer_manager.string(),
                        core::WithInstallerCatalog(
                            {"--runtime-root", runtime_root.string(), "--select", record.pack_id},
                            core::EngineInstallerCatalog()));
                }
                if (menu_item("Repair...",
                              EvaluateBackendPackAction(
                                  BackendPackAction::Repair, context, &record))) {
                    backend_pack_maintenance_action_ = 2;
                    backend_pack_maintenance_backend_ = record.backend;
                    backend_pack_maintenance_pack_id_ = record.pack_id;
                    show_backend_pack_maintenance_confirm_ = true;
                }
                ImGui::Separator();
                if (menu_item("Remove...",
                              EvaluateBackendPackAction(
                                  BackendPackAction::Remove, context, &record))) {
                    backend_pack_maintenance_action_ = 0;
                    backend_pack_maintenance_backend_ = record.backend;
                    backend_pack_maintenance_pack_id_ =
                        record.installed_pack_id.empty()
                            ? record.pack_id : record.installed_pack_id;
                    show_backend_pack_maintenance_confirm_ = true;
                }
                ImGui::EndPopup();
            }

            if (details_open) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::Indent();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextDisabled("Pack ID: %s", record.pack_id.c_str());
                ImGui::TextDisabled(
                    "Download size: %s",
                    FormatBackendPackByteSize(record.download_size_bytes).c_str());
                ImGui::TextDisabled(
                    "License: %s", JoinOrUnavailable(record.licenses).c_str());
                ImGui::TextDisabled(
                    "Provider requirement: %s",
                    JoinOrUnavailable(record.provider_requirements).c_str());
                ImGui::TextDisabled(
                    "Catalog support: %s",
                    BackendPackCatalogSupportName(record.catalog_support));
                ImGui::TextDisabled(
                    "Local verification: %s",
                    record.qualification_evidence_available
                        ? (record.training_authorized
                               ? "Current evidence authorizes at least one exact route."
                               : "Current evidence does not authorize normal training.")
                        : "Required after install and before normal training selection.");
                ImGui::PopTextWrapPos();
                ImGui::Unindent();
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (backend_pack_catalog_available_) {
        RenderBackendAddOns(records, installer_manager, runtime_root,
                            installer_manager_available);
    }

    ImGui::Spacing();
    const auto rollback = EvaluateBackendPackAction(
        BackendPackAction::Rollback, context);
    if (ui::DangerButton(ICON_FA_ROTATE_LEFT " Roll back runtime", rollback.enabled,
                         rollback.reason.c_str())) {
        backend_pack_maintenance_action_ = 1;
        backend_pack_maintenance_backend_.clear();
        backend_pack_maintenance_pack_id_.clear();
        show_backend_pack_maintenance_confirm_ = true;
    }
    if (backend_pack_maintenance_queued_) {
        ImGui::SameLine();
        if (ui::PrimaryButton("Exit and Apply")) {
            if (exit_callback_) exit_callback_();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "The bootstrapper applies the exact queued action after the Engine exits");
        }
    }
    if (!backend_pack_maintenance_message_.empty()) {
        ImGui::TextWrapped(
            "%s", backend_pack_maintenance_message_.c_str());
    }

    if (show_backend_pack_maintenance_confirm_) {
        ImGui::OpenPopup("Confirm Backend Maintenance");
        show_backend_pack_maintenance_confirm_ = false;
    }
    ImGui::SetNextWindowPos(
        ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing,
        ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(
        ImVec2(460.0f, 0.0f), ImVec2(640.0f, 420.0f));
    if (ImGui::IsPopupOpen("Confirm Backend Maintenance")) {
        ImGui::SetNextWindowFocus();
    }
    if (ImGui::BeginPopupModal(
            "Confirm Backend Maintenance", nullptr,
            ImGuiWindowFlags_AlwaysAutoResize)) {
        const bool removing = backend_pack_maintenance_action_ == 0;
        const bool repairing = backend_pack_maintenance_action_ == 2;
        ImGui::TextColored(
            t.warning,
            "%s %s", ICON_FA_TRIANGLE_EXCLAMATION,
            removing ? "Remove backend pack after exit?"
                : repairing ? "Repair backend pack after exit?"
                            : "Restore the previous runtime after exit?");
        ImGui::Separator();
        if (removing || repairing) {
            ImGui::BulletText(
                "Pack: %s / %s",
                backend_pack_maintenance_backend_.c_str(),
                backend_pack_maintenance_pack_id_.c_str());
            if (repairing) {
                ImGui::TextWrapped(
                    "The signed helper will replace the complete immutable pack, verify its candidate routes, and reactivate it only if local qualification passes.");
            }
        } else {
            ImGui::BulletText("Action: Roll back the complete runtime set");
        }
        ImGui::BulletText(
            "Runtime: %s generation %llu",
            next_runtime.runtime_set_id.c_str(),
            static_cast<unsigned long long>(next_runtime.generation));
        ImGui::TextWrapped(
            "The device candidate below will not change. The bootstrapper validates the exact runtime identity and applies this action only after the Engine has exited.");
        ImGui::Spacing();
        if (ui::PrimaryButton("Queue for Exit")) {
            runtime::BackendPackMaintenanceRequest request;
            request.action = removing
                ? runtime::BackendPackMaintenanceAction::Remove
                : repairing
                    ? runtime::BackendPackMaintenanceAction::Repair
                    : runtime::BackendPackMaintenanceAction::Rollback;
            request.runtime_set_id = next_runtime.runtime_set_id;
            request.runtime_generation = next_runtime.generation;
            request.backend = backend_pack_maintenance_backend_;
            request.pack_id = backend_pack_maintenance_pack_id_;
            std::string queue_error;
            backend_pack_maintenance_queued_ =
                runtime::QueueBackendPackMaintenanceRequest(
                    runtime_root, request, queue_error);
            backend_pack_maintenance_message_ =
                backend_pack_maintenance_queued_
                    ? "Maintenance queued. Exit the Engine to apply it safely."
                    : "Maintenance was not queued: " + queue_error;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) {
            backend_pack_maintenance_backend_.clear();
            backend_pack_maintenance_pack_id_.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    return verify_requested;
}

}  // namespace cyxwiz
