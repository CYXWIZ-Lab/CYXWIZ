// settings_panel.cpp
#include "gui/panels/settings_panel.h"
#include "gui/icons.h"
#include "gui/ui_widgets.h"
#include "auth/auth_manager.h"
#include "core/config_manager.h"
#include "core/grpc_listen.h"
#include "ipc/daemon_client.h"
#include "common/server_address.h"
#include <spdlog/spdlog.h>
#include <imgui.h>
#include <algorithm>
#include <thread>
#include <cstring>

namespace cyxwiz::servernode::gui {

void SettingsPanel::Render() {
    if (!config_loaded_) {
        config_ = GetBackend().GetConfig();
        // Initialize daemon address from config
        strncpy(daemon_address_, config_.ipc_address.c_str(), sizeof(daemon_address_) - 1);
        daemon_address_[sizeof(daemon_address_) - 1] = '\0';
        config_loaded_ = true;
    }
    // Until something is changed here, what is saved now: the server can also be
    // chosen on the sign-in screen.
    if (!config_changed_) config_ = loaded_ = GetBackend().GetConfig();

    ImGui::PushFont(ImGui::GetIO().Fonts->Fonts[2]);
    ImGui::Text("%s Settings", ICON_FA_GEAR);
    ImGui::PopFont();
    ImGui::Separator();
    ImGui::Spacing();

    if (ImGui::BeginTabBar("SettingsTabs")) {
        if (ImGui::BeginTabItem("General")) {
            ImGui::Text("Node Name (empty: CyxWiz-Node- and the start of its id)");
            char name_buf[256] = {};
            strncpy(name_buf, config_.node_name.c_str(), sizeof(name_buf) - 1);
            if (ImGui::InputText("##NodeName", name_buf, sizeof(name_buf))) {
                config_.node_name = name_buf;
                config_changed_ = true;
            }

            ImGui::Text("Region (what the node list shows; empty: unknown)");
            char region_buf[64] = {};
            strncpy(region_buf, config_.region.c_str(), sizeof(region_buf) - 1);
            if (ImGui::InputText("##Region", region_buf, sizeof(region_buf))) {
                config_.region = region_buf;
                config_changed_ = true;
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Network")) {
            RenderNetworkTab();
            ImGui::EndTabItem();
        }

        // Remote Connection Tab - for connecting GUI to remote daemon
        if (ImGui::BeginTabItem("Remote Connection")) {
            RenderRemoteConnectionTab();
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Training")) {
            if (ImGui::Checkbox("Take training jobs", &config_.training_enabled)) {
                config_changed_ = true;
            }

            if (ImGui::InputInt("Jobs at once", &config_.max_concurrent_jobs)) {
                config_.max_concurrent_jobs = std::max(1, config_.max_concurrent_jobs);
                config_changed_ = true;
            }
            ImGui::EndTabItem();
        }

        ImGui::EndTabBar();
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    if (!save_note_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ui::Muted(), "%s", save_note_.c_str());
        ImGui::PopTextWrapPos();
    }
    if (config_changed_) {
        const std::string server = config_.cyxwiz_server;
        const bool server_ok = server.find_first_not_of(" \t") == std::string::npos ||
                               cyxwiz::protocol::ResolveServerAddress(server).error.empty();
        if (ui::PrimaryButton(ICON_FA_FLOPPY_DISK " Save changes", 0.0f, server_ok,
                              "Fix the server address first")) {
            SaveChanges();
        }
        ImGui::SameLine();
        if (ui::SecondaryButton(ICON_FA_ROTATE_LEFT " Discard")) {
            config_changed_ = false;
        }
    }
}

void SettingsPanel::SaveChanges() {
    const auto first = config_.cyxwiz_server.find_first_not_of(" \t");
    config_.cyxwiz_server = first == std::string::npos
                                ? std::string()
                                : config_.cyxwiz_server.substr(first, config_.cyxwiz_server.find_last_not_of(" \t") - first + 1);
    const auto ca_first = config_.server_ca_file.find_first_not_of(" \t");
    config_.server_ca_file = ca_first == std::string::npos
                                 ? std::string()
                                 : config_.server_ca_file.substr(
                                       ca_first, config_.server_ca_file.find_last_not_of(" \t") - ca_first + 1);
    const bool server_changed = ServerSettingsChanged();
    // The CA only changes how the same server is checked: no sign-out.
    const core::NodeConfig before = loaded_;
    const bool ca_changed = config_.server_ca_file != before.server_ca_file;
    const bool port_changed = config_.http_api_port != before.http_api_port || config_.enable_tls != before.enable_tls;
    auto& auth = auth::AuthManager::Instance();
    // A sign-in belongs to the server that issued it.
    if (server_changed && auth.IsAuthenticated()) auth.Logout();
    const std::string path = core::ConfigManager::FindConfigFile();
    if (GetBackend().UpdateConfig(
            [&](core::NodeConfig& saved) { core::ConfigManager::CopyChanges(before, config_, saved); })) {
        save_note_ = "Saved to " + path + ".";
        if (ca_changed) {
            cyxwiz::protocol::SetServerCaFile(config_.server_ca_file);
            spdlog::info("Server CA set to {}", config_.server_ca_file.empty() ? "none (the system's trusted roots)"
                                                                               : config_.server_ca_file);
        }
        if (server_changed) {
            auth.SetApiBaseUrl(config_.AuthApiUrl());
            spdlog::info("CyxWiz server set to {}", config_.cyxwiz_server.empty() ? "none (separate addresses)"
                                                                                  : config_.cyxwiz_server);
        }
        save_note_ += TellDaemon(before, server_changed || ca_changed || port_changed);
    } else {
        save_note_ = "Not saved: " + path + " could not be written.";
    }
    config_changed_ = false;
}

// The daemon takes over the job settings at once; the rest waits for its next
// start. It gets what changed here and nothing else: the daemon behind an
// address on this machine can be another computer's, through an ssh tunnel.
// Returns what to add to the note.
std::string SettingsPanel::TellDaemon(const core::NodeConfig& before, bool restart_needed) {
    const bool job_settings = config_.training_enabled != before.training_enabled ||
                              config_.max_concurrent_jobs != before.max_concurrent_jobs;
    const bool identity = config_.node_name != before.node_name || config_.region != before.region ||
                          config_.central_server != before.central_server;
    auto* daemon = GetDaemonClient();
    ipc::NodeConfig running;
    if ((!job_settings && !identity) || !daemon || !daemon->IsConnected() ||
        !core::OnlyThisMachine(daemon->GetAddress()) || !daemon->GetConfig(running)) {
        return " The daemon uses the new settings after it restarts.";
    }
    core::NodeConfig told;
    told.node_name = running.node_name;
    told.region = running.region;
    told.central_server = running.central_server_address;
    told.training_enabled = running.training_enabled;
    told.max_concurrent_jobs = running.max_concurrent_jobs;
    core::ConfigManager::CopyChanges(before, config_, told);
    running.node_name = told.node_name;
    running.region = told.region;
    running.central_server_address = told.central_server;
    running.training_enabled = told.training_enabled;
    running.max_concurrent_jobs = told.max_concurrent_jobs;
    bool restart_required = false;
    std::string error;
    if (!daemon->SetConfig(running, restart_required, error)) {
        return " The daemon did not take the new settings over (" + error + "); restart it.";
    }
    return restart_needed || restart_required ? " The daemon uses all of the new settings after it restarts."
                                              : " The daemon uses them now.";
}

void SettingsPanel::RenderRemoteConnectionTab() {
    ImGui::TextColored(ImVec4(0.7f, 0.7f, 0.7f, 1.0f),
        "Configure connection to a remote CyxWiz Server Daemon");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // Daemon Address
    ImGui::Text("%s Daemon Address", ICON_FA_SERVER);
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##DaemonAddress", daemon_address_, sizeof(daemon_address_));
    ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f), "Format: hostname:port (e.g., 192.168.1.100:50054)");
    ImGui::Spacing();

    // TLS Settings Section
    ImGui::Spacing();
    if (ImGui::CollapsingHeader(ICON_FA_LOCK " TLS Security Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Indent();

        // Enable TLS checkbox
        ImGui::Checkbox("Enable TLS Encryption", &tls_settings_.enabled);
        if (tls_settings_.enabled) {
            ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f), ICON_FA_LOCK " Secure connection");
        } else {
            ImGui::TextColored(ImVec4(0.8f, 0.5f, 0.2f, 1.0f), ICON_FA_TRIANGLE_EXCLAMATION " Insecure connection");
        }
        ImGui::Spacing();

        // TLS options (only show when TLS is enabled)
        if (tls_settings_.enabled) {
            // CA Certificate Path
            ImGui::Text("CA Certificate Path");
            ImGui::SetNextItemWidth(-80);
            if (ImGui::InputText("##CACertPath", ca_cert_path_, sizeof(ca_cert_path_))) {
                tls_settings_.ca_cert_path = ca_cert_path_;
            }
            ImGui::SameLine();
            if (ImGui::Button(ICON_FA_FOLDER_OPEN "##BrowseCA")) {
                // TODO: File browser dialog
            }
            ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f), "Required for TLS verification");
            ImGui::Spacing();

            // Mutual TLS (optional)
            if (ImGui::TreeNode("Mutual TLS (Optional)")) {
                ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f),
                    "For servers requiring client certificate authentication");
                ImGui::Spacing();

                // Client Certificate
                ImGui::Text("Client Certificate Path");
                ImGui::SetNextItemWidth(-80);
                if (ImGui::InputText("##ClientCertPath", client_cert_path_, sizeof(client_cert_path_))) {
                    tls_settings_.client_cert_path = client_cert_path_;
                }
                ImGui::SameLine();
                if (ImGui::Button(ICON_FA_FOLDER_OPEN "##BrowseClientCert")) {
                    // TODO: File browser dialog
                }

                // Client Key
                ImGui::Text("Client Private Key Path");
                ImGui::SetNextItemWidth(-80);
                if (ImGui::InputText("##ClientKeyPath", client_key_path_, sizeof(client_key_path_))) {
                    tls_settings_.client_key_path = client_key_path_;
                }
                ImGui::SameLine();
                if (ImGui::Button(ICON_FA_FOLDER_OPEN "##BrowseClientKey")) {
                    // TODO: File browser dialog
                }

                ImGui::TreePop();
            }
            ImGui::Spacing();

            // Advanced TLS Options
            if (ImGui::TreeNode("Advanced Options")) {
                // Target Name Override
                ImGui::Text("Server Name Override");
                ImGui::SetNextItemWidth(-1);
                if (ImGui::InputText("##TargetNameOverride", target_name_override_, sizeof(target_name_override_))) {
                    tls_settings_.target_name_override = target_name_override_;
                }
                ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f),
                    "Override expected server name for certificate verification");
                ImGui::Spacing();

                // Skip Verification (development only)
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.9f, 0.3f, 0.3f, 1.0f));
                if (ImGui::Checkbox("Skip Certificate Verification", &tls_settings_.skip_verification)) {
                    if (tls_settings_.skip_verification) {
                        ImGui::OpenPopup("SecurityWarning");
                    }
                }
                ImGui::PopStyleColor();
                ImGui::TextColored(ImVec4(0.9f, 0.3f, 0.3f, 1.0f),
                    ICON_FA_TRIANGLE_EXCLAMATION " DEVELOPMENT ONLY - Not for production!");

                // Security warning popup
                if (ImGui::BeginPopupModal("SecurityWarning", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                    ImGui::Text(ICON_FA_TRIANGLE_EXCLAMATION " Security Warning");
                    ImGui::Separator();
                    ImGui::TextWrapped(
                        "Skipping certificate verification makes the connection vulnerable to "
                        "man-in-the-middle attacks. Only use this option for development and testing.");
                    ImGui::Spacing();
                    if (ImGui::Button("I Understand", ImVec2(120, 0))) {
                        ImGui::CloseCurrentPopup();
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Cancel", ImVec2(120, 0))) {
                        tls_settings_.skip_verification = false;
                        ImGui::CloseCurrentPopup();
                    }
                    ImGui::EndPopup();
                }

                ImGui::TreePop();
            }
        }

        ImGui::Unindent();
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // Connection Test Section
    ImGui::Text("%s Connection Test", ICON_FA_PLUG);
    ImGui::Spacing();

    if (testing_connection_) {
        ImGui::Text(ICON_FA_SPINNER " Testing connection...");
    } else {
        if (ImGui::Button(ICON_FA_PLUG " Test Connection", ImVec2(150, 0))) {
            TestRemoteConnection();
        }
    }

    // Show test result
    if (test_result_valid_) {
        ImGui::SameLine();
        if (test_result_success_) {
            ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f),
                ICON_FA_CHECK " Connected successfully!");
        } else {
            ImGui::TextColored(ImVec4(0.9f, 0.3f, 0.3f, 1.0f),
                ICON_FA_XMARK " %s", test_result_message_.c_str());
        }
    }

    ImGui::Spacing();

    // Connection status indicator
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Text("Current Status:");
    ImGui::SameLine();

    auto* daemon_client = GetDaemonClient();
    bool is_connected = daemon_client && daemon_client->IsConnected();
    if (is_connected) {
        bool is_tls = daemon_client->IsTLSEnabled();
        if (is_tls) {
            ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f),
                ICON_FA_LOCK " Connected (TLS)");
        } else {
            ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.3f, 1.0f),
                ICON_FA_PLUG " Connected (Insecure)");
        }
    } else {
        ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f),
            ICON_FA_PLUG " Not connected");
    }
}

void SettingsPanel::TestRemoteConnection() {
    testing_connection_ = true;
    test_result_valid_ = false;

    // Update TLS settings from buffers
    tls_settings_.ca_cert_path = ca_cert_path_;
    tls_settings_.client_cert_path = client_cert_path_;
    tls_settings_.client_key_path = client_key_path_;
    tls_settings_.target_name_override = target_name_override_;

    // Run test in a detached thread to avoid blocking the UI
    std::thread([this]() {
        std::string error;
        bool success = ipc::DaemonClient::TestConnection(
            daemon_address_,
            tls_settings_,
            error,
            5  // 5 second timeout
        );

        // Update result (safe because ImGui is single-threaded for rendering)
        test_result_success_ = success;
        test_result_message_ = success ? "Success" : error;
        test_result_valid_ = true;
        testing_connection_ = false;
    }).detach();
}

} // namespace cyxwiz::servernode::gui
