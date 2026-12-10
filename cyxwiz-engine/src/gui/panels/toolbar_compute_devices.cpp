// Preferences > Compute devices: one card per physical device with a row per
// route (tofix119 C). Data comes from the shared presentation model so the
// installer's Verification tab shows the same statuses and wording.
#include "toolbar.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../../core/backend_pack_manager_model.h"
#include "../../core/compute_device_presentation.h"
#include "../../core/compute_path_evidence.h"
#include "../../core/route_qualification_service.h"
#include "../../core/route_recommendation.h"
#include "../ui_tokens.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

namespace cyxwiz {
namespace {

struct StatusStyle {
    ImVec4 color;
    const char* icon;
};

StatusStyle StyleFor(ComputeRouteStatus status) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (status) {
        case ComputeRouteStatus::Verified:
            return {t.success, ICON_FA_CIRCLE_CHECK};
        case ComputeRouteStatus::Failed:
            return {t.caution, ICON_FA_TRIANGLE_EXCLAMATION};
        case ComputeRouteStatus::NotSupported:
            return {t.error, ICON_FA_CIRCLE_XMARK};
        case ComputeRouteStatus::NeedsDriverUpdate:
            return {t.warning, ICON_FA_WRENCH};
        case ComputeRouteStatus::Verifying:
            return {t.running, ICON_FA_SPINNER};
        case ComputeRouteStatus::NotVerifiedYet:
            break;
    }
    return {t.pending, ICON_FA_CLOCK};
}

const char* BackendKey(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "cpu";
        case DeviceType::CUDA: return "cuda";
        case DeviceType::OPENCL: return "opencl";
        case DeviceType::ONEAPI: return "oneapi";
        default: return "";
    }
}

void RenderStatus(ComputeRouteStatus status) {
    const auto style = StyleFor(status);
    ImGui::TextColored(style.color, "%s %s", style.icon,
                       ComputeRouteStatusName(status));
}

ComputeVerifyProgress ComputeVerifyProgressOf(const RouteQualificationProgress& p) {
    ComputeVerifyProgress progress;
    progress.backend = p.backend;
    progress.device_id = p.device_id;
    progress.route_index = p.route_index;
    progress.route_count = p.route_count;
    progress.operation_index = p.operation_index;
    progress.operation_count = p.operation_count;
    progress.operation = p.operation;
    progress.provider_id = p.provider_id;
    progress.provider_family = p.provider_family;
    progress.provider_check_index = p.provider_check_index;
    progress.provider_check_count = p.provider_check_count;
    return progress;
}

// Puts the next item on this line when `text` fits there, else on the next;
// true when it stayed on the line
bool SameLineIfFits(const char* text) {
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x >= ImGui::CalcTextSize(text).x) return true;
    ImGui::NewLine();
    return false;
}

// The route's GPU provider line, under its summary: an icon, "GPU provider",
// the name, the state, and one wrapped line of what it runs or what failed
void RenderProviderLine(const ComputeProviderView& provider) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto style = StyleFor(provider.status);
    ImGui::TextColored(style.color, "%s", style.icon);
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::TextDisabled("GPU provider");
    SameLineIfFits(provider.name.c_str());
    ImGui::TextColored(t.text_bright, "%s", provider.name.c_str());
    const std::string state = "\xC2\xB7 " + provider.state_text;
    // The separator dot only joins the state to the name on one line
    const bool joined = SameLineIfFits(state.c_str());
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(style.color, "%s", joined ? state.c_str() : provider.state_text.c_str());
    if (!provider.text.empty()) ImGui::TextDisabled("%s", provider.text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
}

// Under Details: the provider's module and one row per check, in a tinted
// block one step from the card
void RenderProviderDetails(const ComputeProviderView& provider) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_raised);
    ImGui::BeginChild("provider", ImVec2(0.0f, 0.0f),
                      ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::TextColored(t.text_bright, "GPU provider");
    if (ImGui::BeginTable("module", 4, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("k1", ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("v1", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("k2", ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("v2", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        for (size_t d = 0; d < provider.details.size(); ++d) {
            if (d % 2 == 0) ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", provider.details[d].first.c_str());
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(provider.details[d].second.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndTable();
    }
    if (!provider.checks.empty() && ImGui::BeginTable("checks", 4, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("check", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("difference", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("time", ImGuiTableColumnFlags_WidthStretch, 0.7f);
        const auto right_aligned = [](const char* text, bool dim) {
            const float width = ImGui::CalcTextSize(text).x;
            const float avail = ImGui::GetContentRegionAvail().x;
            if (avail > width) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - width);
            if (dim) ImGui::TextDisabled("%s", text);
            else ImGui::TextUnformatted(text);
        };
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextDisabled("What it runs");
        ImGui::TableNextColumn();
        ImGui::TextDisabled("Check");
        ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("Largest difference from ArrayFire");
        ImGui::PopTextWrapPos();
        ImGui::TableNextColumn();
        right_aligned("Check time", true);
        for (const auto& check : provider.checks) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(check.what.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(StyleFor(check.status).color, "%s", check.result.c_str());
            ImGui::PopTextWrapPos();
            if (!check.detail.empty()) ui::Tooltip(check.detail.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(check.largest_difference.c_str());
            ImGui::TableNextColumn();
            right_aligned(check.check_time.c_str(), false);
        }
        ImGui::EndTable();
    }
    if (!provider.checks_note.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", provider.checks_note.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

}  // namespace

std::string ToolbarPanel::VerificationProgressText(const RouteQualificationProgress& progress) {
    return ComputeVerifyProgressText(ComputeVerifyProgressOf(progress));
}

void ToolbarPanel::RenderComputeDeviceCards(
    const ComputeDeviceCardsContext& context) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto snapshot = GetRouteQualificationSnapshot();
    std::string verifying_backend;
    int verifying_device = -1;
    std::optional<ComputeVerifyProgress> verify_progress;
    if (context.verification_running && route_qualification_service_) {
        verify_progress = ComputeVerifyProgressOf(route_qualification_service_->GetProgress());
        verifying_backend = verify_progress->backend;
        verifying_device = verify_progress->device_id;
    }
    // What the Engine did with Verify's provider checks (applied at start and
    // after each Verify)
    const auto provider_use = LastAppliedComputePathEvidence();

    std::vector<ComputeRouteInput> inputs;
    std::vector<size_t> input_index;
    for (size_t i = 0; i < cached_devices_.size(); ++i) {
        const auto& cached = cached_devices_[i];
        ComputeRouteInput input;
        input.type = static_cast<DeviceType>(cached.type);
        input.device_id = cached.device_id;

        DeviceInfo device;
        device.type = input.type;
        device.device_id = cached.device_id;
        device.name = cached.name;
        device.name_known = !cached.name.empty();
        device.name_is_fallback =
            cached.name_is_fallback && !cached.name_from_qualification;
        device.memory_total = cached.memory_total;
        device.memory_available = cached.memory_available;
        device.memory_total_known = cached.memory_total_known;
        device.memory_available_known = cached.memory_available_known;
        device.kind = static_cast<DeviceKind>(cached.kind);
        device.identity_confidence =
            static_cast<DeviceIdentityConfidence>(cached.identity_confidence);
        device.provider = cached.provider;
        device.provider_known = cached.provider_known;
        device.driver_version = cached.driver_version;
        device.driver_version_known = cached.driver_version_known;
        device.hardware_vendor_id = cached.hardware_vendor_id;
        device.hardware_vendor_id_known = cached.hardware_vendor_id_known;
        device.pci_location_known = cached.pci_location_known;
        device.pci_domain = cached.pci_domain;
        device.pci_bus = cached.pci_bus;
        device.pci_device = cached.pci_device;
        device.pci_function = cached.pci_function;
        device.physical_fingerprint = cached.physical_fingerprint;
        device.physical_fingerprint_known = cached.physical_fingerprint_known;
        device.metadata_status =
            static_cast<DeviceMetadataStatus>(cached.metadata_status);
        device.device_selectable = cached.device_selectable;
        device.execution_validated = cached.execution_validated;
        input.device = device;
        input.cuda_compute_capability = cached.cuda_compute_capability;

        if (cached.qualification_evidence_available && snapshot.has_value()) {
            for (const auto& record : snapshot->routes) {
                if (record.type == input.type &&
                    record.device_id == input.device_id) {
                    input.evidence = record;
                    input.checked_at = snapshot->captured_at;
                    break;
                }
            }
        }
        for (const auto& applied : provider_use) {
            if (applied.type == input.type && applied.device_id == input.device_id) {
                input.provider_use.push_back(applied);
            }
        }

        if (input.type == DeviceType::CPU) {
            input.pack_label = "Engine base";
        } else {
            for (const auto& pack : backend_pack_catalog_records_) {
                if (pack.backend == BackendKey(input.type)) {
                    input.pack_label =
                        (pack.backend == "cuda"     ? std::string("CUDA")
                         : pack.backend == "opencl" ? std::string("OpenCL")
                                                    : std::string("oneAPI")) +
                        " pack";
                    if (pack.download_size_bytes > 0) {
                        input.pack_label += " · " +
                            FormatBackendPackByteSize(pack.download_size_bytes);
                    }
                    break;
                }
            }
        }

        ComputeRouteSelectionState selection;
        selection.active = context.is_active && context.is_active(i);
        selection.next_run = context.is_pending && context.is_pending(i);
        selection.saved = context.is_saved && context.is_saved(i);
        selection.selected = selected_device_index_ == static_cast<int>(i);
        selection.training_authorized = cached.training_authorized;
        selection.training_authorization = RouteTrainingAuthorizationStatusName(
            static_cast<RouteTrainingAuthorizationStatus>(
                cached.training_authorization_status));
        selection.qualification_message = cached.qualification_message;
        selection.authorization_message = cached.training_authorization_message;
        input.selection = selection;

        input.verifying = verifying_device == cached.device_id &&
            verifying_backend == BackendKey(input.type);
        if (input.verifying) input.verify_progress = verify_progress;
        input.verification_allowed =
            !context.training_active && !context.verification_running;
        inputs.push_back(std::move(input));
        input_index.push_back(i);
    }

    std::optional<ComputeFastestRoute> fastest;
    if (const auto recommended = RecommendFastestVerifiedRoute(snapshot)) {
        fastest = ComputeFastestRoute{recommended->type, recommended->device_id,
                                      recommended->median_iteration_ms};
    }
    const auto cards = BuildComputeDeviceCards(inputs, fastest);

    // Legend: one vocabulary everywhere.
    ImGui::TextDisabled("Status:");
    for (const auto status :
         {ComputeRouteStatus::Verified, ComputeRouteStatus::NotVerifiedYet,
          ComputeRouteStatus::Failed, ComputeRouteStatus::NotSupported,
          ComputeRouteStatus::NeedsDriverUpdate}) {
        ImGui::SameLine();
        const auto style = StyleFor(status);
        ImGui::TextColored(style.color, "%s", style.icon);
        ImGui::SameLine(0.0f, 4.0f);
        ImGui::TextDisabled("%s", ComputeRouteStatusName(status));
    }
    ImGui::Spacing();

    const auto index_of = [&](const ComputeRouteView& route) -> int {
        for (size_t k = 0; k < inputs.size(); ++k) {
            if (inputs[k].type == route.type &&
                inputs[k].device_id == route.device_id) {
                return static_cast<int>(input_index[k]);
            }
        }
        return -1;
    };
    const float actions_width =
        ui::ButtonWidth("Verify again", ui::ButtonSize::Small) +
        ui::ButtonWidth("Details", ui::ButtonSize::Small) +
        ImGui::GetStyle().ItemSpacing.x * 2.0f;

    for (const auto& card : cards) {
        ImGui::PushID(card.key.c_str());
        ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);  // a card: tinted, no outline
        ImGui::BeginChild("card", ImVec2(0.0f, 0.0f),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::TextColored(t.text_dim, "%s", ICON_FA_MICROCHIP);
        ImGui::SameLine();
        ImGui::Text("%s", card.title.c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("%s", card.subtitle.c_str());
        if (!card.recommended_route.empty()) {
            ImGui::TextColored(t.accent_text,
                               "%s Recommended for training: %s", ICON_FA_STAR,
                               card.recommended_route.c_str());
        } else {
            ImGui::TextDisabled("No recommended route yet");
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", card.recommendation_reason.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Separator();

        for (const auto& route : card.routes) {
            const int index = index_of(route);
            const std::string row_key = card.key + "/" + route.route_label + "/" +
                std::to_string(route.device_id);
            ImGui::PushID(row_key.c_str());
            if (ImGui::BeginTable("route", 4,
                                  ImGuiTableFlags_SizingStretchProp |
                                      (route.recommended ? ImGuiTableFlags_RowBg : 0))) {
                ImGui::TableSetupColumn("route", ImGuiTableColumnFlags_WidthStretch, 1.2f);
                ImGui::TableSetupColumn("status", ImGuiTableColumnFlags_WidthStretch, 1.3f);
                ImGui::TableSetupColumn("summary", ImGuiTableColumnFlags_WidthStretch, 2.8f);
                ImGui::TableSetupColumn("actions", ImGuiTableColumnFlags_WidthFixed,
                                        actions_width);
                ImGui::TableNextRow();

                ImGui::TableNextColumn();
                const bool can_select = route.selectable && index >= 0 &&
                    !context.training_active;
                const bool picked = index >= 0 && selected_device_index_ == index;
                if (ui::GhostButton(picked ? ICON_FA_CIRCLE_DOT "##select" : ICON_FA_CIRCLE "##select", can_select,
                                    "This route cannot be picked now", picked, ui::ButtonSize::Small,
                                    picked ? nullptr : &t.text_dim) &&
                    can_select) {
                    context.request_device(static_cast<size_t>(index));
                }
                if (can_select && ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Pick this route, then Use this device");
                }
                ImGui::SameLine();
                ImGui::Text("%s", route.route_label.c_str());
                if (!route.pack_label.empty()) {
                    ImGui::TextDisabled("%s", route.pack_label.c_str());
                }

                ImGui::TableNextColumn();
                RenderStatus(route.status);

                ImGui::TableNextColumn();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextDisabled("%s", route.summary.c_str());
                const std::string provider_badge = route.provider ? route.provider->badge : std::string();
                if (!route.badges.empty()) {
                    std::string badges;
                    for (const auto& badge : route.badges) {
                        badges += (badges.empty() ? "" : "  ·  ") + badge;
                    }
                    ImGui::TextColored(t.accent_text, "%s",
                                       badges.c_str());
                    if (!provider_badge.empty()) SameLineIfFits(provider_badge.c_str());
                }
                if (!provider_badge.empty()) {
                    ImGui::TextColored(t.caution, "%s", provider_badge.c_str());
                }
                ImGui::PopTextWrapPos();
                if (route.provider) RenderProviderLine(*route.provider);

                ImGui::TableNextColumn();
                if (route.can_verify) {
                    if (ui::SecondaryButton(route.verify_label.c_str()) && index >= 0) {
                        pending_route_verify_index_ = index;
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s", route.verify_hover.c_str());
                    }
                    ImGui::SameLine();
                }
                const bool open = compute_route_details_open_.count(row_key) > 0;
                if (ui::LinkButton(open ? "Hide" : "Details")) {
                    if (open) compute_route_details_open_.erase(row_key);
                    else compute_route_details_open_.insert(row_key);
                }
                ImGui::EndTable();
            }
            if (compute_route_details_open_.count(row_key) > 0 &&
                ImGui::BeginTable("details", 4,
                                  ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_PadOuterX)) {
                ImGui::TableSetupColumn("k1", ImGuiTableColumnFlags_WidthStretch, 0.8f);
                ImGui::TableSetupColumn("v1", ImGuiTableColumnFlags_WidthStretch, 1.6f);
                ImGui::TableSetupColumn("k2", ImGuiTableColumnFlags_WidthStretch, 0.8f);
                ImGui::TableSetupColumn("v2", ImGuiTableColumnFlags_WidthStretch, 1.6f);
                for (size_t d = 0; d < route.details.size(); ++d) {
                    if (d % 2 == 0) ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextDisabled("%s", route.details[d].first.c_str());
                    ImGui::TableNextColumn();
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextUnformatted(route.details[d].second.c_str());
                    ImGui::PopTextWrapPos();
                }
                ImGui::EndTable();
            }
            if (compute_route_details_open_.count(row_key) > 0 && route.provider) {
                RenderProviderDetails(*route.provider);
            }
            ImGui::PopID();
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();
        ImGui::PopID();
        ImGui::Spacing();
    }
}

}  // namespace cyxwiz
