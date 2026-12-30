// settings_panel.h - the node's settings, which the node itself keeps, and how this
// window looks
#pragma once

#include "common/server_ca_view.h"
#include "core/window_settings.h"
#include "gui/server_probe.h"
#include "ipc/node_watch.h"

#include <string>

namespace cyxwiz::servernode::gui {

class SettingsPanel {
public:
    explicit SettingsPanel(ipc::NodeWatch& node) : node_(node) {}
    // `window`: changed here when the owner chooses another look
    void Render(core::WindowSettings& window);

private:
    void General();
    void Server();
    void AddressFields();
    void SeparateAddresses();
    void Training();
    void Models();
    void Account();
    void ItsProgram();
    void Appearance(core::WindowSettings& window);
    void Changes();
    void AskForSettings();
    void Save();
    // A server is another one when the node signs in somewhere else
    bool OtherServer() const;

    ipc::NodeWatch& node_;
    cyxwiz::daemon::GetConfigResponse saved_, edited_;
    int meeting_ = 0;  // the node whose they are
    bool known_ = false, asked_ = false, saving_ = false;
    bool due_ = false;        // they are to be asked for, because they can be others now
    double ask_again_ = 0.0;  // not before, when it could not say them
    std::string said_;        // how the last Save went
    bool went_wrong_ = false;
    std::string problem_;     // what does not work with the saved settings

    ServerProbe probe_;
    cyxwiz::protocol::ServerCaViewCache ca_;
    bool separate_ = false;  // the two addresses are shown
    float foot_ = 0.0f;      // how high what waits to be saved is, in the frame before
};

}  // namespace cyxwiz::servernode::gui
