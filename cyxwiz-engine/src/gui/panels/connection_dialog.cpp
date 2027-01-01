#include "connection_dialog.h"
#include "../ui_buttons.h"
#include "../icons.h"
#include "../node_editor.h"
#include "network/grpc_client.h"
#include "network/job_manager.h"
#include "network/reservation_client.h"
#include "network/p2p_client.h"
#include "core/data_registry.h"
#include "auth/auth_client.h"
#include "core/engine_config.h"
#include "common.pb.h"
#include "job.pb.h"
#include "../ui_tokens.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cstring>
#include <ctime>
#include <filesystem>
#include "network/cloud_job_datasets.h"

// Undefine Windows macros that conflict with protobuf STATUS_* enums
#ifdef STATUS_PENDING
#undef STATUS_PENDING
#endif
#ifdef STATUS_ERROR
#undef STATUS_ERROR
#endif
#ifdef STATUS_IN_PROGRESS
#undef STATUS_IN_PROGRESS
#endif

namespace cyxwiz {

namespace {
// The clock the reservation's end_time (unix seconds) is compared with.
int64_t UnixNow() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}
}  // namespace

ConnectionDialog::ConnectionDialog(network::GRPCClient* client, network::JobManager* job_manager)
    : client_(client), job_manager_(job_manager), show_(false), connecting_(false) {
    // Initialize dataset URI for P2P training
    std::strncpy(dataset_uri_, "remote://engine", sizeof(dataset_uri_) - 1);
    dataset_uri_[sizeof(dataset_uri_) - 1] = '\0';
}

ConnectionDialog::~ConnectionDialog() {
    SetReservationClient(nullptr);
}

void ConnectionDialog::RevokeJobTokens() {
    revoke_job_tokens_ = false;
    if (job_cloud_tokens_.empty()) return;
    network::RevokeCloudJobTokens(datastream_client_, job_cloud_tokens_);
    job_cloud_tokens_.clear();
}

void ConnectionDialog::Render() {
    // MainWindow calls Render even when the dialog is hidden.
    ApplyReservationUpdate();
    if (revoke_job_tokens_) RevokeJobTokens();
    RenderSendQuestion();  // Start over in the training panel asks as well
    if (!show_) {
        return;
    }

    ImGui::SetNextWindowSize(ImVec2(900, 750), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Server Connection", &show_, ImGuiWindowFlags_NoCollapse)) {
        RenderConnectionPanel();

        ImGui::Separator();

        if (client_ && client_->IsConnected()) {
            RefreshGraph();
            // Errors show in every state (TOFIX118: they were hidden while a
            // reservation was active).
            RenderReservationError();
            RenderReservationReceipt();
            RenderReconnectPrompt();
            if (has_active_reservation_) {
                RenderActiveReservationPanel();
            }

            RenderNodeDiscoveryPanel();

            if (SelectedNode() && !has_active_reservation_) {
                RenderReservationPanel();
            }
        } else {
            ImGui::TextColored(ImGui::GetStyle().Colors[ImGuiCol_TextDisabled], "Not connected to the central server");
        }

        RenderLeaveNodePopup();
        RenderStopTrainingPopup();
    }
    ImGui::End();
}

void ConnectionDialog::RenderConnectionPanel() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::SeparatorText("Connection Settings");

    bool is_connected = client_ && client_->IsConnected();

    if (is_connected) {
        ImGui::TextColored(t.success, "Connected");
        ImGui::SameLine();
        ImGui::Text("to %s", client_->GetServerAddress().c_str());
    } else {
        ImGui::TextColored(t.error, "Disconnected");
    }

    ImGui::Spacing();

    // The server in use (TOFIX168 step 3b): one address for the whole Engine,
    // set in Preferences > Servers.
    auto& config = core::EngineConfig::Instance();
    const std::string server = config.GetServerAddress();
    const std::string central = config.GetCentralServerAddress();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Server");
    ImGui::SameLine();
    ImGui::TextUnformatted(server.empty() ? central.c_str() : server.c_str());
    ImGui::SameLine();
    if (ui::LinkButton("Change in Preferences") && open_server_preferences_) {
        open_server_preferences_();
    }

    ImGui::Spacing();

    // Connect/Disconnect button
    if (is_connected) {
        if (ui::SecondaryButton("Disconnect", true, nullptr, ui::ButtonSize::Regular)) {
            spdlog::info("Disconnecting from server...");
            client_->Disconnect();
            connection_error_.clear();

            if (connection_callback_) {
                connection_callback_(false);
            }
        }
    } else {
        if (ui::PrimaryButton(connecting_ ? "Connecting..." : "Connect", !connecting_, "Connecting...")) {
            connecting_ = true;
            connection_error_.clear();

            spdlog::info("Attempting to connect to: {}", central);

            if (client_->Connect(central)) {
                spdlog::info("Successfully connected!");
                connecting_ = false;

                // Also connect reservation client
                if (reservation_client_ && !reservation_client_->IsConnected()) {
                    reservation_client_->Connect(central);
                }

                // Check for active reservations (reconnection support)
                CheckForActiveReservations();

                if (connection_callback_) {
                    connection_callback_(true);
                }
            } else {
                connection_error_ = client_->GetLastError();
                spdlog::error("Connection failed: {}", connection_error_);
                connecting_ = false;

                if (connection_callback_) {
                    connection_callback_(false);
                }
            }
        }
    }

    // Show connection error if any
    if (!connection_error_.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.error, "Error: %s", connection_error_.c_str());
    }
}

void ConnectionDialog::OnServerChanged() {
    if (client_ && client_->IsConnected()) {
        client_->Disconnect();
        if (connection_callback_) connection_callback_(false);
    }
    connection_error_.clear();
    if (reservation_client_) {
        RetireReservationDelivery();
        reservation_client_->ConnectAsync(core::EngineConfig::Instance().GetCentralServerAddress());
    }
}

// RenderActiveJobsPanel removed - jobs are now tracked via P2P Training Progress panel

// ============================================================================
// Node Discovery
// ============================================================================

void ConnectionDialog::RenderNodeDiscoveryPanel() {
    ImGui::SeparatorText(ICON_FA_SERVER " Available Compute Nodes");

    // Auto-refresh node list (only based on time interval, not empty check)
    auto now = std::chrono::steady_clock::now();
    float elapsed = std::chrono::duration<float>(now - last_node_refresh_time_).count();
    if (elapsed > node_refresh_interval_seconds_) {
        RefreshNodeList();
        last_node_refresh_time_ = now;
    }

    // Toolbar
    if (ui::SecondaryButton(ICON_FA_ARROWS_ROTATE " Refresh")) {
        RefreshNodeList();
    }
    ImGui::SameLine();
    if (ui::SecondaryButton(show_search_filters_ ? ICON_FA_FILTER " Hide filters" : ICON_FA_FILTER " Show filters")) {
        show_search_filters_ = !show_search_filters_;
    }
    ImGui::SameLine();
    const auto count = [this](bool network::NodeDisplayInfo::*is) {
        return static_cast<std::size_t>(std::count_if(discovered_nodes_.begin(), discovered_nodes_.end(), [is](const auto& node) { return node.*is; }));
    };
    ImGui::Text("| %s", NodeCountText(count(&network::NodeDisplayInfo::is_online), count(&network::NodeDisplayInfo::used_by_owner)).c_str());

    // Search filters (collapsible)
    if (show_search_filters_) {
        RenderNodeSearchFilters();
    }

    ImGui::Spacing();

    // Node table
    RenderNodeTable();

    // Selected node info
    if (SelectedNode()) {
        ImGui::Spacing();
        RenderSelectedNodeInfo();
    }
}

void ConnectionDialog::RenderNodeTable() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGuiTableFlags table_flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                                   ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable;

    float table_height = 200.0f;
    if (ImGui::BeginTable("node_table", 7, table_flags, ImVec2(0, table_height))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Device", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableSetupColumn("VRAM", ImGuiTableColumnFlags_WidthFixed, 70);
        ImGui::TableSetupColumn("Price/hr", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableSetupColumn("Reputation", ImGuiTableColumnFlags_WidthFixed, 90);
        ImGui::TableSetupColumn("Region", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableHeadersRow();

        for (int i = 0; i < static_cast<int>(discovered_nodes_.size()); i++) {
            const auto& node = discovered_nodes_[i];
            ImGui::TableNextRow();

            // Selection follows the node, not its row: the list refreshes every 10 s.
            const bool is_selected = !selected_node_id_.empty() && node.node_id == selected_node_id_;
            ImGui::PushID(node.node_id.c_str());

            // Status
            ImGui::TableNextColumn();
            if (node.is_online) {
                ImGui::TextColored(t.success, ICON_FA_CIRCLE " On");
            } else if (node.used_by_owner) {
                ImGui::TextColored(t.warning, ICON_FA_CIRCLE " Busy");
            } else {
                ImGui::TextColored(t.pending, ICON_FA_CIRCLE " Off");
            }

            // Name (selectable)
            ImGui::TableNextColumn();
            if (ImGui::Selectable(node.name.c_str(), is_selected, ImGuiSelectableFlags_SpanAllColumns)) {
                selected_node_index_ = i;
                selected_node_id_ = node.node_id;
            }
            if (node.used_by_owner) {
                ImGui::SameLine();
                ImGui::TextDisabled("Busy with its owner's own work");
            }

            // Device type
            ImGui::TableNextColumn();
            if (node.device_type == "CUDA") {
                ImGui::TextColored(t.series[1], "%s", node.device_type.c_str());
            } else if (node.device_type == "OpenCL") {
                ImGui::TextColored(t.series[2], "%s", node.device_type.c_str());
            } else {
                ImGui::Text("%s", node.device_type.c_str());
            }

            // VRAM
            ImGui::TableNextColumn();
            if (node.vram_bytes > 0) {
                double vram_gb = node.vram_bytes / (1024.0 * 1024.0 * 1024.0);
                ImGui::Text("%.1f GB", vram_gb);
            } else {
                ImGui::TextDisabled("-");
            }

            // Price per hour (hourly pricing like AWS/GCP/Azure)
            ImGui::TableNextColumn();
            // Check if node is in free work tier (poor reputation < 50, displayed as < 0.5)
            float rep_check = static_cast<float>(node.reputation_score);
            if (rep_check < 0.5f) {
                // Low reputation node - must do free work to rebuild
                ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION " Free*");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Low reputation node - free work tier");
                }
            } else if (node.price_usd_equivalent > 0) {
                // Show USD price per hour like cloud providers
                ImGui::Text("$%.2f/hr", node.price_usd_equivalent);
            } else if (node.price_per_hour > 0) {
                ImGui::Text("%.2f/hr", node.price_per_hour);
            } else {
                ImGui::TextDisabled("N/A");
            }

            // Reputation
            ImGui::TableNextColumn();
            float rep = static_cast<float>(node.reputation_score);
            ImVec4 rep_color;
            if (rep >= 0.9f) {
                rep_color = t.success;
            } else if (rep >= 0.7f) {
                rep_color = t.warning;
            } else {
                rep_color = t.error;
            }
            ImGui::TextColored(rep_color, "%.0f%%", rep * 100);

            // Region
            ImGui::TableNextColumn();
            ImGui::Text("%s", node.region.c_str());
            ImGui::PopID();
        }

        ImGui::EndTable();
    }
}

void ConnectionDialog::RenderNodeSearchFilters() {
    ImGui::BeginChild("search_filters", ImVec2(0, 100), true);
    ImGui::Text(ICON_FA_MAGNIFYING_GLASS " Search Filters");
    ImGui::Separator();

    // Row 1: Device type, VRAM, Price
    ImGui::SetNextItemWidth(100);
    const char* device_types[] = {"Any", "CUDA", "OpenCL", "CPU"};
    ImGui::Combo("Device", &filter_device_type_, device_types, IM_ARRAYSIZE(device_types));
    ImGui::SameLine();

    ImGui::SetNextItemWidth(80);
    ImGui::DragFloat("Min VRAM (GB)", &filter_min_vram_gb_, 0.5f, 0.0f, 48.0f, "%.1f");
    ImGui::SameLine();

    ImGui::SetNextItemWidth(80);
    ImGui::DragFloat("Max $/hr", &filter_max_price_, 0.01f, 0.0f, 10.0f, "%.2f");

    // Row 2: Reputation, Region, Sort, Free tier
    ImGui::SetNextItemWidth(80);
    ImGui::DragFloat("Min Rep", &filter_min_reputation_, 1.0f, 0.0f, 100.0f, "%.0f%%");  // percent
    ImGui::SameLine();

    ImGui::SetNextItemWidth(80);
    ImGui::InputText("Region", filter_region_, sizeof(filter_region_));
    ImGui::SameLine();

    ImGui::Checkbox("Low-Rep (Free)", &filter_free_tier_only_);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Show only low-reputation nodes\noffering free compute to rebuild trust");
    }
    ImGui::SameLine();

    ImGui::SetNextItemWidth(100);
    const char* sort_options[] = {"Price", "Performance", "Reputation", "Availability"};
    ImGui::Combo("Sort", &filter_sort_by_, sort_options, IM_ARRAYSIZE(sort_options));

    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_MAGNIFYING_GLASS " Search")) {
        SearchNodes();
    }

    ImGui::EndChild();
}

void ConnectionDialog::RenderSelectedNodeInfo() {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto* selected = SelectedNode();
    if (!selected) {
        return;
    }
    const auto& node = *selected;

    ImGui::BeginChild("selected_node_info", ImVec2(0, 120), true);
    ImGui::Text(ICON_FA_CIRCLE_INFO " Selected Node: %s", node.name.c_str());
    ImGui::Separator();

    // Two columns of info
    ImGui::Columns(2, nullptr, false);

    // Left column
    ImGui::Text("Node ID: %s", node.node_id.c_str());
    ImGui::Text("Device: %s", node.device_type.c_str());
    if (node.vram_bytes > 0) {
        double vram_gb = node.vram_bytes / (1024.0 * 1024.0 * 1024.0);
        ImGui::Text("VRAM: %.1f GB", vram_gb);
    }
    ImGui::Text("CPU Cores: %d", node.cpu_cores);
    ImGui::Text("Compute Score: %.0f", node.compute_score);

    ImGui::NextColumn();

    // Right column
    ImGui::Text("Region: %s", node.region.c_str());
    ImGui::Text("Reputation: %.0f%%", node.reputation_score * 100);
    ImGui::Text("Jobs Completed: %lld",
                static_cast<long long>(node.total_jobs_completed));
    ImGui::Text("Billing: Hourly");

    // Price display based on reputation tier
    float rep_score = static_cast<float>(node.reputation_score);
    if (rep_score < 0.5f) {
        // Low reputation - free work tier (must rebuild reputation)
        ImGui::TextColored(t.warning,
            ICON_FA_TRIANGLE_EXCLAMATION " Free Tier (Reputation Recovery)");
        ImGui::TextDisabled("This node has low reputation and must complete");
        ImGui::TextDisabled("free jobs to rebuild trust.");
    } else if (node.price_usd_equivalent > 0) {
        // Normal pricing - show hourly rate like cloud providers
        ImGui::Text("Price: $%.2f/hr", node.price_usd_equivalent);

        // Show discount info
        ImGui::TextDisabled("10%% off for >1hr, 20%% off for >24hr");
    } else if (node.price_per_hour > 0) {
        ImGui::Text("Price: %.2f/hr", node.price_per_hour);
    }

    ImGui::Columns(1);
    ImGui::EndChild();
}

void ConnectionDialog::RefreshNodeList() {
    if (!client_ || !client_->IsConnected()) {
        spdlog::warn("Cannot refresh nodes: not connected to server");
        return;
    }

    spdlog::debug("Refreshing node list...");
    if (client_->ListNodes(discovered_nodes_, true, 50, true)) {
        spdlog::debug("Discovered {} nodes", discovered_nodes_.size());
        // Keep the selection on the same node after the list changes.
        selected_node_index_ = -1;
        for (int i = 0; i < static_cast<int>(discovered_nodes_.size()); ++i) {
            if (discovered_nodes_[i].node_id == selected_node_id_) selected_node_index_ = i;
        }
    } else {
        spdlog::error("Failed to list nodes: {}", client_->GetLastError());
    }
}

void ConnectionDialog::SearchNodes() {
    if (!client_ || !client_->IsConnected()) {
        spdlog::warn("Cannot search nodes: not connected to server");
        return;
    }

    // Build search criteria from filter UI
    network::NodeSearchCriteria criteria;

    // Device type
    switch (filter_device_type_) {
        case 1: criteria.required_device = "CUDA"; break;
        case 2: criteria.required_device = "OpenCL"; break;
        case 3: criteria.required_device = "CPU"; break;
        default: criteria.required_device = ""; break;
    }

    // VRAM (convert GB to bytes)
    if (filter_min_vram_gb_ > 0) {
        criteria.min_vram = static_cast<int64_t>(filter_min_vram_gb_ * 1024 * 1024 * 1024);
    }

    // Price
    criteria.max_price_per_hour = filter_max_price_;
    criteria.require_free_tier = filter_free_tier_only_;

    // Reputation
    criteria.min_reputation = filter_min_reputation_ / 100.0f;

    // Region
    criteria.preferred_region = filter_region_;

    // Sorting
    criteria.sort_by = filter_sort_by_;

    criteria.max_results = 50;

    spdlog::info("Searching for nodes with filters...");
    if (client_->FindNodes(criteria, discovered_nodes_)) {
        spdlog::info("Found {} matching nodes", discovered_nodes_.size());
        // Clear selection since list changed
        selected_node_index_ = -1;
        selected_node_id_.clear();
    } else {
        spdlog::error("Failed to search nodes: {}", client_->GetLastError());
    }
}

// ============================================================================
// Reservation System
// ============================================================================

bool ConnectionDialog::HasActiveReservation() const {
    return has_active_reservation_;
}

const network::ReservationInfo& ConnectionDialog::GetReservation() const {
    return active_reservation_;
}

const network::NodeDisplayInfo* ConnectionDialog::SelectedNode() const {
    if (selected_node_index_ < 0 || selected_node_index_ >= static_cast<int>(discovered_nodes_.size())) return nullptr;
    const auto& node = discovered_nodes_[selected_node_index_];
    return node.node_id == selected_node_id_ ? &node : nullptr;
}

void ConnectionDialog::StartReservation() {
    if (!SelectedNode()) {
        reservation_error_ = "No node selected";
        return;
    }

    if (!reservation_client_) {
        reservation_error_ = "Reservation client not configured";
        return;
    }

    if (!cyxwiz::auth::AuthClient::Instance().IsAuthenticated()) {
        reservation_error_ = "Sign in to reserve a node.";
        return;
    }

    const auto& node = discovered_nodes_[selected_node_index_];
    reserved_node_ = node;

    reserving_ = true;
    reservation_error_.clear();

    spdlog::info("Reserving node {} for {} minutes...", node.node_id, reservation_duration_minutes_);

    // Build job config from node editor
    cyxwiz::protocol::JobConfig job_config;
    if (node_editor_) {
        std::string graph_json = node_editor_->GetGraphJson();
        if (!graph_json.empty() && graph_json != "{}") {
            job_config.set_model_definition(graph_json);
        }
    }
    job_config.set_dataset_uri(dataset_uri_);

    reservation_client_->ReserveNodeAsync(node.node_id, reservation_duration_minutes_, job_config,
                                          reservation_delivery_.BeginRequest());
}

void ConnectionDialog::ApplyReservationUpdate() {
    auto update = reservation_delivery_.Take();
    if (auto* result = std::get_if<ReservationDelivery::Result>(&update)) {
        reserving_ = false;
        if (!result->success) {
            reservation_delivery_.Retire();
            reservation_error_ = std::move(result->error);
            spdlog::error("Reservation failed: {}", reservation_error_);
            return;
        }
        active_reservation_ = std::move(result->info);
        has_active_reservation_ = true;
        reservation_error_.clear();
        has_receipt_ = false;
        jobs_started_ = 0;
        job_files_.clear();
        expired_at_ = 0;
        StartReservationHeartbeat();
    } else if (const auto* heartbeat = std::get_if<ReservationDelivery::Heartbeat>(&update)) {
        if (heartbeat->report.gone) {
            FinishReservation(ReservationEndReason::Lost, heartbeat->report.message);
        } else {
            reservation_seconds_left_ = heartbeat->report.time_remaining;
            reservation_heartbeat_at_ = heartbeat->received;
        }
    }
}

void ConnectionDialog::StartReservationHeartbeat() {
    reservation_seconds_left_ = -1;
    reservation_heartbeat_at_ = 0;
    reservation_client_->StopHeartbeat();
    reservation_client_->SetHeartbeatCallback(reservation_delivery_.BeginHeartbeat());
    reservation_client_->StartHeartbeat(active_reservation_.reservation_id, active_reservation_.job_id);
}

void ConnectionDialog::LeaveNode() {
    if (!has_active_reservation_) return;
    spdlog::info("[LEAVE] Leaving the node; reservation {} keeps running", active_reservation_.reservation_id);

    // A running job is stopped with a checkpoint before the link closes.
    if (p2p_client_ && p2p_client_->IsStreaming()) p2p_client_->StopTraining();
    DisconnectFromNode();
    reservation_delivery_.Retire();
    if (reservation_client_) reservation_client_->StopHeartbeat();

    // The reservation goes to the reconnect prompt with its time left.
    ActiveReservationListing listing;
    listing.reservation_id = active_reservation_.reservation_id;
    listing.node_id = reserved_node_.node_id;
    listing.node_name = reserved_node_.name;
    const long long now = static_cast<long long>(std::time(nullptr));
    const long long server_left = reservation_seconds_left_;
    listing.ends_at = server_left >= 0 ? reservation_heartbeat_at_ + server_left : active_reservation_.end_time;
    found_reservations_.erase(std::remove_if(found_reservations_.begin(), found_reservations_.end(),
                                             [&](const auto& r) { return r.reservation_id == listing.reservation_id; }),
                              found_reservations_.end());
    if (listing.ends_at > now) found_reservations_.push_back(listing);

    has_active_reservation_ = false;
    active_reservation_ = network::ReservationInfo{};
    reserved_node_ = network::NodeDisplayInfo{};
    expired_at_ = 0;
    reservation_seconds_left_ = -1;
    reservation_heartbeat_at_ = 0;
    reservation_error_.clear();
}

void ConnectionDialog::FinishReservation(ReservationEndReason reason, const std::string& error) {
    const long long now = static_cast<long long>(std::time(nullptr));
    ReservationEndFacts facts;
    facts.node_name = reserved_node_.name.empty() ? active_reservation_.node_endpoint : reserved_node_.name;
    facts.ended_at = reason == ReservationEndReason::TimeRanOut && active_reservation_.end_time > 0
                         ? std::min<long long>(now, active_reservation_.end_time)
                         : now;
    facts.reason = reason;
    facts.seconds_used = active_reservation_.start_time > 0 ? facts.ended_at - active_reservation_.start_time : -1;
    facts.jobs_started = jobs_started_;
    facts.error = error;
    facts.reservation_id = active_reservation_.reservation_id;

    // The node has ended its side (time ran out) or was told (release): only
    // close the Engine's side here. Monitoring stops first so the panel does
    // not read the client during the disconnect; its cards stay.
    if (p2p_training_panel_) p2p_training_panel_->StopMonitoring();
    if (p2p_client_) {
        p2p_client_->StopTrainingStream();
        if (p2p_client_->IsConnected()) p2p_client_->Disconnect();
    }
    reservation_delivery_.Retire();
    if (reservation_client_) reservation_client_->StopHeartbeat();
    RevokeJobTokens();

    receipt_facts_ = facts;
    has_receipt_ = true;
    has_active_reservation_ = false;
    active_reservation_ = network::ReservationInfo{};
    reserved_node_ = network::NodeDisplayInfo{};
    expired_at_ = 0;
    reservation_seconds_left_ = -1;
    reservation_heartbeat_at_ = 0;
    spdlog::info("Reservation ended ({})",
                 reason == ReservationEndReason::TimeRanOut ? "time ran out" : "the central server no longer knows it");
}

void ConnectionDialog::DisconnectFromNode() {
    spdlog::info("[DISCONNECT] Disconnecting from the node; the reservation stays");
    RevokeJobTokens();
    // Cancel a pending download and stop monitoring before the client goes:
    // both read p2p_client_.
    if (p2p_training_panel_) {
        p2p_training_panel_->CancelDownloadAndWait();
        p2p_training_panel_->StopMonitoring();
    }
    if (p2p_client_ && p2p_client_->IsStreaming()) {
        p2p_client_->StopTraining();  // lets the node close the stream sooner
    }
    if (p2p_client_) {
        p2p_client_->StopTrainingStream();
        p2p_client_->Disconnect();
    }
}

void ConnectionDialog::ConnectToReservedNode() {
    if (!has_active_reservation_) {
        reservation_error_ = "No active reservation";
        return;
    }

    if (!p2p_client_) {
        reservation_error_ = "P2P client not configured";
        return;
    }

    spdlog::info("Connecting to reserved node at {}...", active_reservation_.node_endpoint);

    // Connect to node with auth token
    if (p2p_client_->ConnectToNode(
            active_reservation_.node_endpoint,
            active_reservation_.job_id,
            active_reservation_.p2p_auth_token)) {
        spdlog::info("P2P connected to reserved node!");

        // Start monitoring with P2P training panel if available
        if (p2p_training_panel_) {
            p2p_training_panel_->StartMonitoring(
                active_reservation_.job_id,
                active_reservation_.node_endpoint
            );
        }

        reservation_error_.clear();
    } else {
        reservation_error_ = "Failed to connect to node: " + p2p_client_->GetLastError();
        spdlog::error("{}", reservation_error_);
    }
}

// What the node's owner sees of the job in its list.
std::string ConnectionDialog::JobName() const {
    if (!node_editor_) return {};
    const auto name = std::filesystem::path(node_editor_->GetCurrentFilePath()).stem().u8string();
    return {name.begin(), name.end()};  // a message's text is UTF-8
}

void ConnectionDialog::StartP2PTraining() {
    spdlog::info("[DEBUG] StartP2PTraining called (INITIAL training, not new job)");
    spdlog::info("  IsConnected: {}", p2p_client_ ? p2p_client_->IsConnected() : false);
    spdlog::info("  IsStreaming: {}", p2p_client_ ? p2p_client_->IsStreaming() : false);
    spdlog::info("  IsWaitingForNewJob: {}", p2p_client_ ? p2p_client_->IsWaitingForNewJob() : false);

    if (!p2p_client_ || !p2p_client_->IsConnected()) {
        reservation_error_ = "Not connected to node. Please connect first.";
        return;
    }

    if (!node_editor_) {
        reservation_error_ = "Node editor not configured";
        return;
    }

    // Get the model definition from NodeEditor
    // An edit inside the one-second refresh interval invalidates the estimate.
    RefreshGraph(true);
    const auto& graph_json = estimate_.Graph();
    if (!graph_known_) {
        reservation_error_ = "No model defined. Please create a model in CyxWiz Studio.";
        return;
    }
    if (AskBeforeSending(graph_json, {}, [this] { StartP2PTraining(); })) return;
    RememberSentFiles(active_reservation_.job_id);

    spdlog::info("Starting P2P training (direct to Server Node)...");
    spdlog::info("  Model definition: {} chars", graph_json.size());
    spdlog::info("  Dataset URI: {}", dataset_uri_);
    const auto loop = graph_loop_;
    spdlog::info("  Epochs: {} (from the graph)", loop.epochs);
    spdlog::info("  Batch Size: {} (from the graph)", loop.batch_size);

    // Build JobConfig for P2P transmission to Server Node
    // The reservation already covers payment; the job carries no payment details.
    cyxwiz::protocol::JobConfig config;
    config.set_job_id(active_reservation_.job_id);
    config.set_job_type(cyxwiz::protocol::JOB_TYPE_TRAINING);
    config.set_priority(cyxwiz::protocol::PRIORITY_NORMAL);
    config.set_name(JobName());
    config.set_model_definition(graph_json);
    config.set_dataset_uri(dataset_uri_);
    // The graph's Data Loader node owns these; the job carries the same
    // numbers so the node's records and the panel agree with the graph.
    config.set_batch_size(loop.batch_size);
    config.set_epochs(loop.epochs);
    config.set_required_device(cyxwiz::protocol::DEVICE_CUDA);
    // The Engine's measurement; the node's admission compares it with its
    // device (TOFIX118 P4b). 0 = not measured, the node skips the check.
    config.set_estimated_memory(static_cast<int64_t>(CurrentJobFitCard().estimated_memory));

    // The previous job's tokens go first (one job runs at a time); this
    // job's are revoked on any return before it is running.
    RevokeJobTokens();
    struct RevokeUnlessRunning {
        ConnectionDialog* dialog;
        bool running = false;
        ~RevokeUnlessRunning() {
            if (!running) dialog->RevokeJobTokens();
        }
    } job_tokens{this};

    // remote://: the node fetches the graph's dataset files from the Engine
    // (TOFIX118 P2). Registered before the job is sent so the node's first
    // request is answered; refused graphs never reach the node.
    if (std::string(dataset_uri_).find("remote://") == 0) {
        std::string dataset_error;
        if (!p2p_client_->RegisterJobDatasets(active_reservation_.job_id, graph_json, datastream_client_,
                                              core::EngineConfig::Instance().GetCloudGatewayAddress(),
                                              network::CloudAccessTtlSeconds(active_reservation_.end_time, UnixNow()),
                                              config, dataset_error, &job_cloud_tokens_)) {
            reservation_error_ = "Cannot train this graph remotely: " + dataset_error;
            spdlog::error("{}", reservation_error_);
            return;
        }
    }

    // Send job config directly to Server Node via P2P
    std::string uri_str(dataset_uri_);
    bool send_success = false;

    if (!uri_str.empty()) {
        send_success = p2p_client_->SendJobWithDatasetURI(config, uri_str);
    } else {
        send_success = p2p_client_->SendJob(config);
    }

    last_rejection_reason_ = send_success ? std::string() : p2p_client_->GetLastRejectionReason();
    if (!send_success) {
        // A refusal is shown on the fit card with its category; other
        // failures (network, auth) keep the plain error line.
        if (last_rejection_reason_.empty()) {
            reservation_error_ = "Failed to send job to node: " + p2p_client_->GetLastError();
        }
        spdlog::error("Failed to send job to node: {}", p2p_client_->GetLastError());
        return;
    }

    spdlog::info("Job config sent to Server Node successfully via P2P");

    // Start monitoring on the P2P training panel
    if (p2p_training_panel_) {
        // Set the P2P client on the panel
        p2p_training_panel_->SetP2PClient(p2p_client_);

        // Store training config for .cyxmodel export
        p2p_training_panel_->SetTrainingConfig(
            graph_json,
            loop.epochs,
            loop.batch_size,
            0.001f  // Default learning rate
        );

        // Start monitoring
        p2p_training_panel_->StartMonitoring(
            active_reservation_.job_id,
            active_reservation_.node_endpoint
        );

        // Make the panel visible
        p2p_training_panel_->Show();

        spdlog::info("P2P Training Panel: Started monitoring for job {}", active_reservation_.job_id);
    }
    ++jobs_started_;

    // Set up progress callbacks - forward to P2P training panel only (no console log)
    p2p_client_->SetProgressCallback([this](const network::TrainingProgress& progress) {
        // Forward to P2P training panel if available
        if (p2p_training_panel_) {
            p2p_training_panel_->OnProgressUpdate(progress);
        }
    });

    p2p_client_->SetCompletionCallback([this](const network::TrainingComplete& complete) {
        spdlog::info("Training completed! Success: {}", complete.success);
        revoke_job_tokens_ = true;  // the node has its dataset files
        if (p2p_training_panel_) {
            p2p_training_panel_->OnTrainingComplete(complete);
        }
    });

    p2p_client_->SetErrorCallback([this](const std::string& error, bool is_fatal) {
        spdlog::error("Training error: {} (fatal: {})", error, is_fatal);
        if (p2p_training_panel_) {
            p2p_training_panel_->OnErrorUpdate(error, is_fatal);
        }
        if (is_fatal) {
            reservation_error_ = "Training error: " + error;
            revoke_job_tokens_ = true;
        }
    });

    // Start bidirectional training stream with Server Node
    if (!p2p_client_->StartTrainingStream(active_reservation_.job_id)) {
        reservation_error_ = "Failed to start training stream: " + p2p_client_->GetLastError();
        spdlog::error("{}", reservation_error_);
        return;
    }

    job_tokens.running = true;
    spdlog::info("P2P training started successfully!");
    spdlog::info("  Job ID: {}", active_reservation_.job_id);
    spdlog::info("  Training on Server Node: {}", active_reservation_.node_endpoint);

    reservation_error_.clear();
}

void ConnectionDialog::RetireReservationDelivery() {
    reservation_delivery_.Retire();
    reserving_ = false;
    if (reservation_client_) {
        reservation_client_->Disconnect();
        reservation_client_->SetHeartbeatCallback(nullptr);
    }
}

void ConnectionDialog::SetReservationClient(std::shared_ptr<network::ReservationClient> client) {
    if (reservation_client_ == client) return;
    RetireReservationDelivery();
    reservation_client_ = std::move(client);
}

bool ConnectionDialog::ExtendActiveReservation(int additional_minutes) {
    if (!reservation_client_ || !has_active_reservation_) {
        reservation_error_ = "No active reservation to extend.";
        return false;
    }
    int64_t new_expires = 0;
    std::string token;
    if (!reservation_client_->ExtendReservation(active_reservation_.reservation_id, additional_minutes, new_expires,
                                                token)) {
        reservation_error_ = "Could not extend the reservation: " + reservation_client_->GetLastError();
        return false;
    }
    active_reservation_.end_time = new_expires;
    active_reservation_.p2p_auth_token = token;
    reservation_seconds_left_ = new_expires - static_cast<int64_t>(std::time(nullptr));
    reservation_heartbeat_at_ = static_cast<long long>(std::time(nullptr));
    // The node enforces the end it knows; without the new token it would stop
    // at the old one.
    if (p2p_client_ && p2p_client_->IsConnected() && !p2p_client_->SendReservationExtension(token)) {
        reservation_error_ = "Extended, but the node did not get the new end time: " + p2p_client_->GetLastError();
        return false;
    }
    reservation_error_.clear();
    return true;
}

void ConnectionDialog::SetP2PTrainingPanel(P2PTrainingPanel* panel) {
    p2p_training_panel_ = panel;
    if (!panel) return;
    panel->SetRecoveryActions(
        [this](const std::string& job_id) { StartNewP2PTraining(job_id); },
        [this]() { StartNewP2PTraining(); });
}

void ConnectionDialog::StartNewP2PTraining(const std::string& resume_job_id) {
    spdlog::info("[DEBUG] StartNewP2PTraining called");
    spdlog::info("  IsConnected: {}", p2p_client_ ? p2p_client_->IsConnected() : false);
    spdlog::info("  IsStreaming: {}", p2p_client_ ? p2p_client_->IsStreaming() : false);
    spdlog::info("  IsWaitingForNewJob: {}", p2p_client_ ? p2p_client_->IsWaitingForNewJob() : false);

    if (!p2p_client_ || !p2p_client_->IsConnected()) {
        reservation_error_ = "Not connected to node. Please connect first.";
        return;
    }

    const bool resuming = !resume_job_id.empty();
    if (!p2p_client_->IsWaitingForNewJob() && !(resuming && !p2p_client_->IsStreaming())) {
        reservation_error_ = "Server Node is not ready for a new job.";
        return;
    }

    if (!node_editor_) {
        reservation_error_ = "Node editor not configured";
        return;
    }

    // Get the model definition from NodeEditor
    // An edit inside the one-second refresh interval invalidates the estimate.
    RefreshGraph(true);
    const auto& graph_json = estimate_.Graph();
    if (!graph_known_) {
        reservation_error_ = "No model defined. Please create a model in CyxWiz Studio.";
        return;
    }
    if (AskBeforeSending(graph_json, resume_job_id, [this, resume_job_id] { StartNewP2PTraining(resume_job_id); })) return;

    spdlog::info("Starting NEW P2P training within existing reservation...");
    spdlog::info("  Model definition: {} chars", graph_json.size());
    spdlog::info("  Dataset URI: {}", dataset_uri_);
    const auto loop = graph_loop_;
    spdlog::info("  Epochs: {} (from the graph)", loop.epochs);
    spdlog::info("  Batch Size: {} (from the graph)", loop.batch_size);

    // Build new JobConfig for the new training run
    // Generate a new job ID for this run (within same reservation)
    // Resuming sends the same job id again: the node finds its checkpoint
    // under that id and continues (TOFIX118 P4e-3).
    std::string new_job_id = resuming ? resume_job_id
                                      : active_reservation_.job_id + "_" + std::to_string(std::time(nullptr));
    RememberSentFiles(new_job_id);

    cyxwiz::protocol::JobConfig config;
    config.set_job_id(new_job_id);
    config.set_job_type(cyxwiz::protocol::JOB_TYPE_TRAINING);
    config.set_priority(cyxwiz::protocol::PRIORITY_NORMAL);
    config.set_name(JobName());
    config.set_model_definition(graph_json);
    config.set_dataset_uri(dataset_uri_);
    config.set_batch_size(loop.batch_size);
    config.set_epochs(loop.epochs);
    config.set_required_device(cyxwiz::protocol::DEVICE_CUDA);
    config.set_estimated_memory(static_cast<int64_t>(CurrentJobFitCard().estimated_memory));

    // The previous job's tokens go first (one job runs at a time); this
    // job's are revoked on any return before it is running.
    RevokeJobTokens();
    struct RevokeUnlessRunning {
        ConnectionDialog* dialog;
        bool running = false;
        ~RevokeUnlessRunning() {
            if (!running) dialog->RevokeJobTokens();
        }
    } job_tokens{this};

    // remote://: the node fetches the graph's dataset files from the Engine
    // (TOFIX118 P2). Registered before the job is sent so the node's first
    // request is answered; refused graphs never reach the node.
    if (std::string(dataset_uri_).find("remote://") == 0) {
        std::string dataset_error;
        if (!p2p_client_->RegisterJobDatasets(new_job_id, graph_json, datastream_client_,
                                              core::EngineConfig::Instance().GetCloudGatewayAddress(),
                                              network::CloudAccessTtlSeconds(active_reservation_.end_time, UnixNow()),
                                              config, dataset_error, &job_cloud_tokens_)) {
            reservation_error_ = "Cannot train this graph remotely: " + dataset_error;
            spdlog::error("{}", reservation_error_);
            return;
        }
    }

    // Check if streaming is active - if not, we need to reconnect and use SendJob + StartTrainingStream
    // This happens when user stopped previous training and wants to start a new one
    bool send_success = false;
    // Called before the node can answer: its refusal belongs to the new job
    const auto show_new_job = [&] {
        if (!p2p_training_panel_) return;
        // Store training config for .cyxmodel export
        p2p_training_panel_->SetTrainingConfig(
            graph_json,
            loop.epochs,
            loop.batch_size,
            0.001f  // Default learning rate
        );

        p2p_training_panel_->StartMonitoring(
            new_job_id,
            active_reservation_.node_endpoint
        );
        p2p_training_panel_->Show();
        spdlog::info("P2P Training Panel: Started monitoring for new job {}", new_job_id);
    };
    if (p2p_client_->IsStreaming()) {
        // Stream is active, use SendNewJobConfig to send via existing stream
        spdlog::info("Stream active - sending new job config via existing stream");
        show_new_job();
        send_success = p2p_client_->SendNewJobConfig(config);
        if (!send_success && p2p_training_panel_) {
            p2p_training_panel_->OnErrorUpdate("The job could not be sent to the node.", true);
        }
    } else {
        // Stream is not active (was stopped/closed), need to reconnect and use SendJob + StartTrainingStream
        spdlog::info("Stream not active - need to reconnect to node first");

        // Reconnect to the node using the stored reservation info
        if (!active_reservation_.node_endpoint.empty() && !active_reservation_.p2p_auth_token.empty()) {
            spdlog::info("Reconnecting to node at {} for new training...", active_reservation_.node_endpoint);

            // Disconnect existing connection if any
            p2p_client_->Disconnect();

            // Reconnect with the ORIGINAL job_id (the auth token was issued for this job_id)
            // The new_job_id is only used for tracking this specific training session
            if (!p2p_client_->ConnectToNode(
                    active_reservation_.node_endpoint,
                    active_reservation_.job_id,  // Use original job_id to match auth token
                    active_reservation_.p2p_auth_token,
                    "CyxWiz-Engine/1.0.0")) {
                reservation_error_ = "Failed to reconnect to node: " + p2p_client_->GetLastError();
                spdlog::error("{}", reservation_error_);
                return;
            }
            spdlog::info("Reconnected to node successfully");
        } else {
            reservation_error_ = "Cannot reconnect: missing node endpoint or auth token";
            spdlog::error("{}", reservation_error_);
            return;
        }

        // Now send the job via RPC
        std::string uri_str(dataset_uri_);
        if (!uri_str.empty()) {
            send_success = p2p_client_->SendJobWithDatasetURI(config, uri_str);
        } else {
            send_success = p2p_client_->SendJob(config);
        }

        if (send_success) {
            // Set up callbacks for the new training session
            p2p_client_->SetProgressCallback([this](const network::TrainingProgress& progress) {
                if (p2p_training_panel_) {
                    p2p_training_panel_->OnProgressUpdate(progress);
                }
            });

            p2p_client_->SetErrorCallback([this](const std::string& error, bool is_fatal) {
                spdlog::error("Training error (fatal={}): {}", is_fatal, error);
                if (p2p_training_panel_) {
                    p2p_training_panel_->OnErrorUpdate(error, is_fatal);
                }
                if (is_fatal) {
                    reservation_error_ = "Training error: " + error;
                    revoke_job_tokens_ = true;
                }
            });

            // Start the training stream
            show_new_job();
            if (!p2p_client_->StartTrainingStream(new_job_id)) {
                reservation_error_ = "Failed to start training stream: " + p2p_client_->GetLastError();
                spdlog::error("{}", reservation_error_);
                if (p2p_training_panel_) p2p_training_panel_->OnErrorUpdate(reservation_error_, true);
                return;
            }
            spdlog::info("Training stream restarted successfully");
        }
    }

    last_rejection_reason_ = send_success ? std::string() : p2p_client_->GetLastRejectionReason();
    if (!send_success) {
        if (last_rejection_reason_.empty()) {
            reservation_error_ = "Failed to send new job config: " + p2p_client_->GetLastError();
        }
        spdlog::error("Failed to send new job config: {}", p2p_client_->GetLastError());
        return;
    }

    spdlog::info("New job config sent to Server Node successfully!");

    job_tokens.running = true;
    ++jobs_started_;
    spdlog::info("New P2P training started successfully!");
    spdlog::info("  New Job ID: {}", new_job_id);
    spdlog::info("  Training on Server Node: {}", active_reservation_.node_endpoint);

    reservation_error_.clear();
}

void ConnectionDialog::CheckForActiveReservations() {
    if (!reservation_client_ || !reservation_client_->IsConnected()) {
        spdlog::debug("Cannot check active reservations: reservation client not connected");
        return;
    }

    if (!cyxwiz::auth::AuthClient::Instance().IsAuthenticated()) {
        spdlog::debug("Cannot check active reservations: not signed in");
        return;
    }

    std::vector<cyxwiz::protocol::ActiveReservationInfo> active_reservations;
    if (reservation_client_->GetActiveReservations(active_reservations)) {
        // The node list names the nodes; fetch it before listing them.
        RefreshNodeList();
        found_reservations_.clear();
        for (const auto& active : active_reservations) {
            ActiveReservationListing listing;
            listing.reservation_id = active.reservation_id();
            listing.node_id = active.node_id();
            listing.ends_at = static_cast<long long>(std::time(nullptr)) + active.time_remaining_seconds();
            listing.engine_connected = active.engine_connected();
            listing.jobs_completed = active.jobs_completed();
            for (const auto& node : discovered_nodes_) {
                if (node.node_id == listing.node_id) listing.node_name = node.name;
            }
            found_reservations_.push_back(listing);
        }
        spdlog::info("Found {} active reservation(s)", found_reservations_.size());
    } else {
        reservation_error_ = "Could not check for active reservations: " + reservation_client_->GetLastError();
    }
}

void ConnectionDialog::ReconnectToReservation(const std::string& reservation_id) {
    if (reserving_) {
        reservation_error_ = "Wait for the pending reservation before reconnecting.";
        return;
    }
    if (!reservation_client_) {
        reservation_error_ = "Reservation client not configured";
        return;
    }

    if (!cyxwiz::auth::AuthClient::Instance().IsAuthenticated()) {
        reservation_error_ = "Sign in to reconnect to a reservation.";
        return;
    }

    spdlog::info("Reconnecting to reservation: {}", reservation_id);

    // Get new P2P token for reconnection
    std::string p2p_token;
    int64_t token_expires;
    std::string node_endpoint;
    int64_t time_remaining;

    if (!reservation_client_->GetReconnectionToken(
            reservation_id,
            p2p_token, token_expires, node_endpoint, time_remaining)) {
        reservation_error_ = "Failed to get reconnection token: " + reservation_client_->GetLastError();
        spdlog::error("{}", reservation_error_);
        return;
    }

    // Populate active_reservation_ with reconnection info
    active_reservation_.reservation_id = reservation_id;
    active_reservation_.job_id = reservation_id;  // Job ID is same as reservation ID
    active_reservation_.node_endpoint = node_endpoint;
    active_reservation_.p2p_auth_token = p2p_token;
    active_reservation_.p2p_token_expires = token_expires;
    active_reservation_.start_time = 0;  // not known from the reconnect token
    active_reservation_.end_time = static_cast<int64_t>(std::time(nullptr)) + time_remaining;

    // The node as listed, so the card and the fit card know its device.
    reserved_node_ = network::NodeDisplayInfo{};
    const auto found = std::find_if(found_reservations_.begin(), found_reservations_.end(),
                                    [&](const auto& r) { return r.reservation_id == reservation_id; });
    if (found != found_reservations_.end()) {
        for (const auto& node : discovered_nodes_) {
            if (node.node_id == found->node_id) reserved_node_ = node;
        }
        found_reservations_.erase(found);
    }

    has_active_reservation_ = true;
    has_receipt_ = false;
    jobs_started_ = 0;
    job_files_.clear();
    expired_at_ = 0;
    reservation_error_.clear();

    spdlog::info("Reconnected to reservation successfully!");
    spdlog::info("  Reservation ID: {}", reservation_id);
    spdlog::info("  Node endpoint: {}", node_endpoint);
    spdlog::info("  Time remaining: {} seconds", time_remaining);

    StartReservationHeartbeat();
}

} // namespace cyxwiz
