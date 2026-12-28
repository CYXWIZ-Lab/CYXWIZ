// settings_panel.h - Node configuration
#pragma once
#include "gui/server_panel.h"
#include "core/backend_manager.h"
#include "ipc/daemon_client.h"
#include "gui/server_probe.h"
#include "common/server_ca_view.h"
#include <string>

namespace cyxwiz::servernode::gui {

class SettingsPanel : public ServerPanel {
public:
    SettingsPanel() : ServerPanel("Settings") {}
    void Render() override;

private:
    void RenderRemoteConnectionTab();
    void RenderNetworkTab();  // settings_network.cpp (TOFIX168 step 3b)
    // The server's private CA under the address (TOFIX192 T1c), saved with
    // the other settings.
    void RenderServerCaRow(const std::string& address);
    cyxwiz::protocol::ServerCaViewCache server_ca_view_;
    bool ServerSettingsChanged() const;
    void SaveChanges();
    std::string TellDaemon(const core::NodeConfig& before, bool restart_needed);
    void TestRemoteConnection();

    core::NodeConfig config_;  // as edited here
    core::NodeConfig loaded_;  // as it was when config_ was read: what differs was changed here
    bool config_loaded_ = false;
    bool config_changed_ = false;
    std::string save_note_;  // where Save wrote, and when the daemon uses it

    // Settings > Network
    ServerProbe server_probe_;
    bool show_separate_addresses_ = false;

    // Remote connection settings
    char daemon_address_[256] = "localhost:50054";
    ipc::TLSConnectionSettings tls_settings_;

    // Path buffers for TLS certificate files
    char ca_cert_path_[512] = "";
    char client_cert_path_[512] = "";
    char client_key_path_[512] = "";
    char target_name_override_[256] = "";

    // Connection test state
    bool testing_connection_ = false;
    bool test_result_valid_ = false;
    bool test_result_success_ = false;
    std::string test_result_message_;
};

} // namespace cyxwiz::servernode::gui
